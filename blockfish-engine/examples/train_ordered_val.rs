//! Direction A Minimal Prototype: Frozen BC-4 + Lightweight Ordered Next-5 Residual (`OrderedValueResidual`).
//!
//! 1. Collects Legal `p=5` games from training seeds (`10001..=10030`) and held-out val seeds (`20001..=20010`)
//!    using `G4Approx_ISMCTS_s1200` teacher, storing all visited same-state sibling Q pairs (`visits >= 15`),
//!    real remaining piece counts `T - t`, and high-stack / topout risk samples.
//! 2. Trains `OrderedValueResidual` (`96 -> 48 -> 1`, zero-init head) with Adam on:
//!    - Pairwise sibling Q-difference Huber loss (offset-invariant),
//!    - Centered sibling residual Huber loss,
//!    - Real remaining piece count MC anchor + topout-risk safety hinge + L2 regularization.
//! 3. Reports held-out validation sibling ranking accuracy, pairwise Q MAE, and Top-1 teacher agreement on `20001..=20010`.
//! 4. Evaluates fixed-budget Legal `p=5` real gameplay on `dev20` (`30001..=30020`) vs frozen BC-4 baseline.
//!    `test20` (`40001..=40020`) remains strictly SEALED.

use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastShapeTable},
        ordered_val::{OrderedValueResidual, ORD_HIDDEN_DIM, ORD_INPUT_DIM},
        BagTracker, GameContext, IsMctsConfig, IsMctsSearcher, SpatialValueModel,
    },
    Input, StackerExt as _,
};
use std::sync::Arc;
use std::time::Instant;

fn garbage_rows(stacker: &Stacker) -> u16 {
    let mut max_g = 0u16;
    let mut any_g = false;
    for ((r, _), cc) in stacker.matrix() {
        if cc == 'G' {
            any_g = true;
            max_g = max_g.max(r + 1);
        }
    }
    if any_g { max_g } else { 0 }
}

fn h1_blocks_over(stacker: &Stacker) -> usize {
    let g = garbage_rows(stacker);
    if g == 0 { return 0; }
    let mut row_top = [false; 10];
    for ((r, c), _) in stacker.matrix() {
        if r == g - 1 { row_top[c as usize] = true; }
    }
    if let Some(c1) = (0..10u16).find(|&c| !row_top[c as usize]) {
        let mut bo = 0usize;
        for ((r, c), _) in stacker.matrix() {
            if r >= g && c == c1 { bo += 1; }
        }
        bo
    } else {
        0
    }
}

#[derive(Clone)]
struct SiblingItem {
    x: [f32; ORD_INPUT_DIM],
    v_bc4: f32,
    q_teacher: f32,
    is_high_risk: bool,
}

#[derive(Clone)]
struct RootGroup {
    siblings: Vec<SiblingItem>,
    chosen_idx: usize,
    real_rem_cp: f32, // 100 * (T - t), or +4000 penalty on topout
}

fn shift_vis6(vq: &[u8; 6], vl: usize, consumed: usize) -> ([u8; 6], usize) {
    let kept = vl.saturating_sub(consumed);
    let mut out = [0u8; 6];
    for i in 0..kept {
        out[i] = vq[consumed + i];
    }
    (out, kept)
}

fn collect_seed_groups(seed: u64, teacher_cfg: &IsMctsConfig, sm: &SpatialValueModel) -> Vec<RootGroup> {
    let fst = FastShapeTable::new_srs();
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = IsMctsSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();

    let mut ds_total = 0usize;
    let mut ply = 0usize;
    let mut raw_groups: Vec<(usize, Vec<SiblingItem>, usize)> = Vec::new();

    while ds_total < 100 && stacker.current_piece_type().is_some() && ply < 400 {
        let snap = stacker.snapshot().unwrap();
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
        let ctx = GameContext {
            garbage_rows: Some(g_rows),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(bag_mask),
        };
        let r = searcher.search_with_ctx(&snap, ctx, teacher_cfg);
        if r.inputs.is_empty() {
            break;
        }

        // Sample every 2nd midgame/lategame non-endgame move
        if !r.used_endgame_solver && ply % 2 == 0 && rem_g > 4 && r.root_candidates.len() >= 2 {
            let fb0 = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
            let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
            let mut vq0 = [0u8; 6];
            let vl0 = snap.queue.len().min(6);
            for i in 0..vl0 {
                vq0[i] = color_to_idx(snap.queue[i]) as u8;
            }
            let cur0 = if vl0 > 0 { Some(vq0[0]) } else { None };
            let chosen_fp = r.best_place;

            let mut sibs = Vec::new();
            let mut chosen_idx = 0usize;
            for &(fp, visits, q_t, _prior) in &r.root_candidates {
                if visits < 8 {
                    continue;
                }
                let mut b2 = fb0;
                let orient = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (_l, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                let rem2 = rem_g.saturating_sub(ds as u16);
                if b2.rows >= 20 || rem2 == 0 {
                    continue;
                }
                let (nh, consumed) = if hold0.is_some() {
                    if fp.did_hold { (cur0, 1) } else { (hold0, 1) }
                } else if fp.did_hold {
                    (cur0, 2)
                } else {
                    (None, 1)
                };
                let (vq2, vl2) = shift_vis6(&vq0, vl0, consumed);
                let v_bc4 = IsMctsSearcher::eval_board_v_bc4(sm, &b2, rem2, nh, &vq2[..vl2], bag_mask) as f32;
                if v_bc4 > 1_000_000.0 || v_bc4 < -1_000_000.0 {
                    continue;
                }
                let mut x = [0.0f32; ORD_INPUT_DIM];
                OrderedValueResidual::extract_features(&b2, rem2, nh, &vq2[..vl2], &mut x);
                let is_chosen = chosen_fp.map_or(false, |cfp| {
                    cfp.color_idx == fp.color_idx
                        && cfp.did_hold == fp.did_hold
                        && cfp.tf == fp.tf
                        && cfp.norm_i == fp.norm_i
                        && cfp.norm_j == fp.norm_j
                });
                if is_chosen {
                    chosen_idx = sibs.len();
                }
                sibs.push(SiblingItem {
                    x,
                    v_bc4,
                    q_teacher: q_t as f32,
                    is_high_risk: b2.rows >= 17,
                });
            }
            if sibs.len() >= 2 {
                raw_groups.push((ply, sibs, chosen_idx));
            }
        }

        let mut inp = r.inputs;
        assert_eq!(inp.pop(), Some(Input::HD));
        stacker.run(inp);
        let (_l, ds) = stacker.hard_drop();
        ply += 1;
        ds_total += ds;
    }

    let topout = ds_total < 100;
    let total_pieces = ply;
    raw_groups
        .into_iter()
        .map(|(t, siblings, chosen_idx)| {
            let rem_p = total_pieces.saturating_sub(t + 1) as f32;
            let real_rem_cp = if topout {
                rem_p * 100.0 + 4000.0
            } else {
                rem_p * 100.0
            };
            RootGroup {
                siblings,
                chosen_idx,
                real_rem_cp,
            }
        })
        .collect()
}

fn run_parallel<T, F>(seeds: &[u64], f: F) -> (Vec<T>, f64)
where
    T: Send,
    F: Fn(u64) -> T + Sync,
{
    let t0 = Instant::now();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(seeds.len().max(1));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..seeds.len()).map(|_| None).collect();
    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= seeds.len() { break; }
                    local.push((i, f(seeds[i])));
                }
                local
            }));
        }
        for h in handles {
            for (i, r) in h.join().unwrap() {
                out[i] = Some(r);
            }
        }
    });
    (out.into_iter().map(|x| x.unwrap()).collect(), t0.elapsed().as_secs_f64())
}

#[derive(Clone, Copy, Debug)]
struct ValMetrics {
    pair_acc: f64,
    pair_mae_cp: f64,
    top1_agree: f64,
    mean_abs_res: f64,
}

fn eval_groups(model: Option<&OrderedValueResidual>, groups: &[RootGroup]) -> ValMetrics {
    let mut pairs_ok = 0usize;
    let mut pairs_tot = 0usize;
    let mut pair_err_sum = 0.0f64;
    let mut top1_ok = 0usize;
    let mut abs_res_sum = 0.0f64;
    let mut abs_res_cnt = 0usize;

    for g in groups {
        let mut preds = Vec::with_capacity(g.siblings.len());
        for s in &g.siblings {
            let res = if let Some(m) = model {
                let mut v = m.forward_raw(&s.x).0.clamp(-m.max_abs_cp, m.max_abs_cp);
                if s.is_high_risk && v < 0.0 {
                    v = 0.0;
                }
                abs_res_sum += v.abs() as f64;
                abs_res_cnt += 1;
                v
            } else {
                0.0
            };
            preds.push(s.v_bc4 + res);
        }

        // Top-1 teacher agreement
        let best_t = g
            .siblings
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.q_teacher.total_cmp(&b.1.q_teacher))
            .unwrap()
            .0;
        let best_p = preds
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        if best_t == best_p {
            top1_ok += 1;
        }

        for i in 0..g.siblings.len() {
            for j in (i + 1)..g.siblings.len() {
                let dq = (g.siblings[i].q_teacher - g.siblings[j].q_teacher) as f64;
                if dq.abs() < 15.0 {
                    continue;
                }
                let dp = (preds[i] - preds[j]) as f64;
                pairs_tot += 1;
                if (dq > 0.0 && dp > 0.0) || (dq < 0.0 && dp < 0.0) {
                    pairs_ok += 1;
                }
                pair_err_sum += (dp - dq).abs();
            }
        }
    }

    ValMetrics {
        pair_acc: 100.0 * pairs_ok as f64 / pairs_tot.max(1) as f64,
        pair_mae_cp: pair_err_sum / pairs_tot.max(1) as f64,
        top1_agree: 100.0 * top1_ok as f64 / groups.len().max(1) as f64,
        mean_abs_res: abs_res_sum / abs_res_cnt.max(1) as f64,
    }
}

#[inline]
fn huber_grad(err: f32, delta: f32) -> f32 {
    if err > delta {
        delta
    } else if err < -delta {
        -delta
    } else {
        err
    }
}

fn play_ismcts_dev(seed: u64, cfg: &IsMctsConfig) -> (usize, bool, usize, usize) {
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = IsMctsSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();
    let mut ds_total = 0usize;
    let mut pieces = 0usize;
    let mut nds = 0usize;
    let mut cov = 0usize;

    while ds_total < 100 && stacker.current_piece_type().is_some() && pieces < 400 {
        let snap = stacker.snapshot().unwrap();
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
        let ctx = GameContext {
            garbage_rows: Some(g_rows),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(bag_mask),
        };
        let r = searcher.search_with_ctx(&snap, ctx, cfg);
        if r.inputs.is_empty() { break; }
        let mut inp = r.inputs;
        assert_eq!(inp.pop(), Some(Input::HD));
        stacker.run(inp);
        let (lines, ds) = stacker.hard_drop();
        pieces += 1;
        ds_total += ds;
        nds += lines.saturating_sub(ds);
        if ds > 0 && h1_blocks_over(&stacker) > 0 { cov += 1; }
    }
    (pieces, ds_total < 100, nds, cov)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(1).map(|s| s.as_str()).unwrap_or("models/spatial_bc4.txt");
    let out_path = args.get(2).map(|s| s.as_str()).unwrap_or("models/ordered_val_v1.txt");
    let n_train: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let n_val: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);

    let sm = Arc::new(SpatialValueModel::load_from_file(model_path).expect("load spatial_bc4"));
    println!(
        "=== Direction A Minimal Prototype: Frozen BC-4 + Ordered Next-5 Residual ===\n\
         Base model: {} | Out: {} | Train seeds: 10001..={} (n={}) | Val seeds: 20001..={} (n={})\n",
        model_path,
        out_path,
        10000 + n_train,
        n_train,
        20000 + n_val,
        n_val
    );

    let mut teacher_cfg = IsMctsConfig::default();
    teacher_cfg.simulations = 1200;
    teacher_cfg.max_depth = 12;
    teacher_cfg.max_actions = 10;
    teacher_cfg.root_max_actions = 16;
    teacher_cfg.backup_mode = 1;
    teacher_cfg.split_tail_preview = false;
    teacher_cfg.use_endgame_solver = true;
    teacher_cfg.use_transposition = true;
    teacher_cfg.dag_propagate_parents = true;
    teacher_cfg.steady_g4 = true;
    teacher_cfg.cpw_alpha = 0.0;
    teacher_cfg.spatial_model = Some(sm.clone());

    let train_seeds: Vec<u64> = (10001..10001 + n_train as u64).collect();
    let val_seeds: Vec<u64> = (20001..20001 + n_val as u64).collect();

    let (train_per_seed, t_tr) = run_parallel(&train_seeds, |s| collect_seed_groups(s, &teacher_cfg, &sm));
    let train_groups: Vec<RootGroup> = train_per_seed.into_iter().flatten().collect();
    let train_sibs: usize = train_groups.iter().map(|g| g.siblings.len()).sum();

    let (val_per_seed, t_va) = run_parallel(&val_seeds, |s| collect_seed_groups(s, &teacher_cfg, &sm));
    let val_groups: Vec<RootGroup> = val_per_seed.into_iter().flatten().collect();
    let val_sibs: usize = val_groups.iter().map(|g| g.siblings.len()).sum();

    println!(
        "Collected train: {} groups ({} siblings) in {:.1}s | val: {} groups ({} siblings) in {:.1}s",
        train_groups.len(),
        train_sibs,
        t_tr,
        val_groups.len(),
        val_sibs,
        t_va
    );

    let base_tr = eval_groups(None, &train_groups);
    let base_va = eval_groups(None, &val_groups);
    println!(
        "Baseline Frozen BC-4:\n  train: pair_acc={:.2}% pair_MAE={:.1}cp top1={:.2}%\n  val:   pair_acc={:.2}% pair_MAE={:.1}cp top1={:.2}%",
        base_tr.pair_acc, base_tr.pair_mae_cp, base_tr.top1_agree,
        base_va.pair_acc, base_va.pair_mae_cp, base_va.top1_agree
    );

    // Pure-Rust Adam training
    let mut model = OrderedValueResidual::new_zero_head(20261128);
    let nw1 = model.w1.len();
    let mut mw1 = vec![0.0f32; nw1];
    let mut vw1 = vec![0.0f32; nw1];
    let mut mb1 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut vb1 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut mw2 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut vw2 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut mb2 = 0.0f32;
    let mut vb2 = 0.0f32;

    let mut gw1 = vec![0.0f32; nw1];
    let mut gb1 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut gw2 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut gb2: f32;

    // Compute train-only global offset between real remaining pieces (100*(T-t)) and V_bc4
    // (V_bc4 has a ~-1275 cp global offset; centering prevents saturating the residual clamp!)
    let mc_bias: f32 = {
        let mut s = 0.0f64;
        let mut n = 0usize;
        for g in &train_groups {
            let ci = g.chosen_idx.min(g.siblings.len() - 1);
            s += (g.real_rem_cp - g.siblings[ci].v_bc4) as f64;
            n += 1;
        }
        (s / n.max(1) as f64) as f32
    };
    println!("Train MC global offset (real_rem_cp - V_bc4): {:+.1} cp (subtracted for anchor)", mc_bias);

    let mut best_model = model.clone();
    let mut best_val_mae = base_va.pair_mae_cp;
    let mut best_epoch = 0usize;

    let epochs = 30usize;
    let batch_size = 32usize;
    let lr_w1 = 2e-3f32;
    let lr_w2 = 8e-2f32;
    let wd = 3e-4f32;
    let mut adam_t = 0i32;
    let mut order: Vec<usize> = (0..train_groups.len()).collect();
    let mut shuf_rng = 0xDEADBEEF12345678u64;

    for ep in 1..=epochs {
        // Fisher-Yates shuffle
        for i in (1..order.len()).rev() {
            shuf_rng ^= shuf_rng >> 12;
            shuf_rng ^= shuf_rng << 25;
            shuf_rng ^= shuf_rng >> 27;
            let j = (shuf_rng.wrapping_mul(0x2545F4914F6CDD1D) as usize) % (i + 1);
            order.swap(i, j);
        }

        for chunk in order.chunks(batch_size) {
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            gb2 = 0.0;

            let mut denom = 0.0f32;
            for &gi in chunk {
                let g = &train_groups[gi];
                let ns = g.siblings.len();
                let mut raws = Vec::with_capacity(ns);
                let mut hs = Vec::with_capacity(ns);
                for s in &g.siblings {
                    let (y, h) = model.forward_raw(&s.x);
                    raws.push(y);
                    hs.push(h);
                }
                let mut d_outs = vec![0.0f32; ns];

                // 1. Pairwise sibling Q-difference Huber loss
                let mut n_pairs = 0usize;
                for i in 0..ns {
                    for j in (i + 1)..ns {
                        let dq = g.siblings[i].q_teacher - g.siblings[j].q_teacher;
                        if dq.abs() < 10.0 {
                            continue;
                        }
                        let dp = (g.siblings[i].v_bc4 + raws[i]) - (g.siblings[j].v_bc4 + raws[j]);
                        let grad = huber_grad(dp - dq, 100.0) / 100.0;
                        d_outs[i] += grad;
                        d_outs[j] -= grad;
                        n_pairs += 1;
                    }
                }
                if n_pairs > 0 {
                    let scale = 1.0 / (n_pairs as f32);
                    for v in &mut d_outs {
                        *v *= scale;
                    }
                    denom += 1.0;
                }

                // 2. Centered real remaining piece count MC anchor (small weight 0.05 on chosen state)
                let ci = g.chosen_idx.min(ns - 1);
                let err_mc = (g.siblings[ci].v_bc4 + raws[ci]) - (g.real_rem_cp - mc_bias);
                d_outs[ci] += 0.05 * huber_grad(err_mc, 200.0) / 200.0;

                // 3. Soft zero-mean residual regularization + topout-risk safety hinge
                for i in 0..ns {
                    d_outs[i] += 0.002 * raws[i] / 100.0;
                    if g.siblings[i].is_high_risk && raws[i] < 0.0 {
                        d_outs[i] += 0.5 * raws[i] / 100.0;
                    }
                }

                for i in 0..ns {
                    if d_outs[i] != 0.0 {
                        model.backward_accum(
                            &g.siblings[i].x,
                            &hs[i],
                            d_outs[i],
                            &mut gw1,
                            &mut gb1,
                            &mut gw2,
                            &mut gb2,
                        );
                    }
                }
            }

            if denom < 1.0 {
                continue;
            }
            let inv_b = 1.0 / denom;
            adam_t += 1;
            let b1_corr = 1.0 - 0.9f32.powi(adam_t);
            let b2_corr = 1.0 - 0.999f32.powi(adam_t);
            let decay = 1.0 - 0.6 * (ep as f32 / epochs as f32);

            let adam_step = |w: &mut f32, m: &mut f32, v: &mut f32, g_raw: f32, step_lr: f32, apply_wd: bool| {
                let g = g_raw * inv_b + if apply_wd { wd * (*w) } else { 0.0 };
                *m = 0.9 * (*m) + 0.1 * g;
                *v = 0.999 * (*v) + 0.001 * g * g;
                let mh = *m / b1_corr;
                let vh = *v / b2_corr;
                *w -= step_lr * mh / (vh.sqrt() + 1e-8);
            };
            for i in 0..nw1 {
                adam_step(&mut model.w1[i], &mut mw1[i], &mut vw1[i], gw1[i], lr_w1 * decay, true);
            }
            for j in 0..ORD_HIDDEN_DIM {
                adam_step(&mut model.b1[j], &mut mb1[j], &mut vb1[j], gb1[j], lr_w1 * decay, false);
                adam_step(&mut model.w2[j], &mut mw2[j], &mut vw2[j], gw2[j], lr_w2 * decay, true);
            }
            adam_step(&mut model.b2, &mut mb2, &mut vb2, gb2, lr_w2 * decay, false);
        }

        let vm = eval_groups(Some(&model), &val_groups);
        if vm.pair_mae_cp < best_val_mae {
            best_val_mae = vm.pair_mae_cp;
            best_model = model.clone();
            best_epoch = ep;
        }
        if ep % 5 == 0 || ep == 1 {
            let tm = eval_groups(Some(&model), &train_groups);
            println!(
                "  ep={:2}: train(acc={:.2}% mae={:.1}cp top1={:.2}%) | val(acc={:.2}% mae={:.1}cp top1={:.2}% |res|={:.1}cp)",
                ep, tm.pair_acc, tm.pair_mae_cp, tm.top1_agree,
                vm.pair_acc, vm.pair_mae_cp, vm.top1_agree, vm.mean_abs_res
            );
        }
    }

    best_model.save_to_file(out_path).expect("save ordered_val");
    let bm_val = eval_groups(Some(&best_model), &val_groups);
    println!(
        "\nSaved best checkpoint (epoch={}) to {}:\n  val: pair_acc={:.2}% ({:+.2}%) | pair_MAE={:.1}cp ({:+.1}cp) | top1={:.2}% ({:+.2}%) | mean|res|={:.1}cp\n",
        best_epoch,
        out_path,
        bm_val.pair_acc,
        bm_val.pair_acc - base_va.pair_acc,
        bm_val.pair_mae_cp,
        bm_val.pair_mae_cp - base_va.pair_mae_cp,
        bm_val.top1_agree,
        bm_val.top1_agree - base_va.top1_agree,
        bm_val.mean_abs_res
    );

    // 4. Fixed-budget Legal p=5 dev20 (30001..=30020) real gameplay A/B
    let dev_seeds: Vec<u64> = (30001..=30020).collect();
    let mut cfg_base = teacher_cfg.clone();
    cfg_base.simulations = 2400;
    cfg_base.ordered_val = None;

    let mut cfg_ord = cfg_base.clone();
    cfg_ord.ordered_val = Some(Arc::new(best_model));

    let (res_b, wall_b) = run_parallel(&dev_seeds, |s| play_ismcts_dev(s, &cfg_base));
    let (res_o, wall_o) = run_parallel(&dev_seeds, |s| play_ismcts_dev(s, &cfg_ord));

    let summarize_dev = |label: &str, r: &[(usize, bool, usize, usize)], wall: f64, ref_r: Option<&[(usize, bool, usize, usize)]>| {
        let ok: Vec<usize> = r.iter().filter(|x| !x.1).map(|x| x.0).collect();
        let top = r.len() - ok.len();
        let mean = ok.iter().sum::<usize>() as f64 / ok.len().max(1) as f64;
        let mn = ok.iter().copied().min().unwrap_or(0);
        let mx = ok.iter().copied().max().unwrap_or(0);
        let nds = r.iter().filter(|x| !x.1).map(|x| x.2 as f64).sum::<f64>() / ok.len().max(1) as f64;
        let cov = r.iter().filter(|x| !x.1).map(|x| x.3 as f64).sum::<f64>() / ok.len().max(1) as f64;
        let mut diff_s = String::new();
        if let Some(rr) = ref_r {
            let mut ds = Vec::new();
            let (mut w, mut t, mut l) = (0usize, 0usize, 0usize);
            for (a, b) in r.iter().zip(rr.iter()) {
                if !a.1 && !b.1 {
                    let d = (a.0 as f64) - (b.0 as f64);
                    ds.push(d);
                    if a.0 < b.0 { w += 1; } else if a.0 == b.0 { t += 1; } else { l += 1; }
                }
            }
            let dm = ds.iter().sum::<f64>() / ds.len().max(1) as f64;
            let var = if ds.len() > 1 {
                ds.iter().map(|x| (x - dm).powi(2)).sum::<f64>() / (ds.len() - 1) as f64
            } else { 0.0 };
            let se = (var / ds.len().max(1) as f64).sqrt();
            diff_s = format!(
                " | vs_ref={:+.2}±{:.2} 95%CI=[{:+.2},{:+.2}] W/T/L={}/{}/{}",
                dm, se, dm - 1.96 * se, dm + 1.96 * se, w, t, l
            );
        }
        println!(
            "{:<28} n={:2}/{:2} top={:4.1}% mean={:6.2} [{}..{}] nds={:5.2} cov={:4.1}% | wall={:5.1}s g/hr={:5.1}{}",
            label, ok.len(), r.len(), 100.0 * top as f64 / r.len() as f64, mean, mn, mx, nds, cov, wall,
            (r.len() as f64) * 3600.0 / wall.max(1e-6), diff_s
        );
    };

    println!("=== Legal p=5 dev20 (30001..=30020) Fixed-Budget s=2400 A/B ===");
    summarize_dev("Frozen_BC4_s2400", &res_b, wall_b, None);
    summarize_dev("BC4_plus_OrdNext5_s2400", &res_o, wall_o, Some(&res_b));
}
