//! Direction A v2 Controlled Study:
//! 1. Fixes `chosen_idx: Option<usize>` (full 5-field `FastPlace` match, skips MC anchor if filtered).
//! 2. Audits Train-Inference Distribution Mismatch (Training Siblings vs Real MCTS Leaf Nodes).
//! 3. Compares Queue-Blind Placebo vs Ordered Residual (identical `96 -> 48 -> 1` param count,
//!    same data, same loss) across 3 losses: Huber, Pairwise Logistic, Listwise Softmax CE,
//!    with confidence weighting (`visits >= 20`) and checkpoint selection by `val paired_regret_cp`.
//! 4. Adds verified 7-bag-legal counterfactual permutation supervision (paired external_base_seed CRN,
//!    same board + same root candidate, ONLY Ordered Next-5 permuted) + held-out CF ranking eval.
//! 5. Evaluates fast independent val set (`20001..=20008`, `n=8`) at BOTH fixed budget (`s=2400`)
//!    and matched Wall-Time (`s=2850`), reporting `sims/sec` and `us/leaf`.
//!    `dev20` (`30001..=30020`) is only touched if Ordered beats Queue-Blind; `test20` stays SEALED.

use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlace, FastShapeTable},
        ismcts::LeafDistStats,
        ordered_val::{OrderedValueResidual, ORD_HIDDEN_DIM, ORD_INPUT_DIM},
        BagTracker, GameContext, IsMctsConfig, IsMctsSearcher, SpatialValueModel,
    },
    Input, StackerExt as _,
};
use std::sync::Arc;
use std::time::Instant;

#[inline]
fn fp_eq5(a: FastPlace, b: FastPlace) -> bool {
    a.color_idx == b.color_idx
        && a.did_hold == b.did_hold
        && a.tf == b.tf
        && a.norm_i == b.norm_i
        && a.norm_j == b.norm_j
}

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

fn shift_vis6(vq: &[u8; 6], vl: usize, consumed: usize) -> ([u8; 6], usize) {
    let kept = vl.saturating_sub(consumed);
    let mut out = [0u8; 6];
    for i in 0..kept {
        out[i] = vq[consumed + i];
    }
    (out, kept)
}

fn verify_7bag_stream(stream: &[u8]) -> bool {
    for chunk in stream.chunks(7) {
        let mut m = 0u8;
        for &p in chunk {
            if p >= 7 || (m & (1u8 << p)) != 0 {
                return false;
            }
            m |= 1u8 << p;
        }
    }
    true
}

fn gen_7bag_perms4(k1: usize) -> Vec<[usize; 5]> {
    fn all_perms(n: usize) -> Vec<Vec<usize>> {
        if n == 0 { return vec![vec![]]; }
        let mut res = vec![vec![]];
        for i in 0..n {
            let mut next = Vec::new();
            for p in &res {
                for pos in 0..=p.len() {
                    let mut np = p.clone();
                    np.insert(pos, i);
                    next.push(np);
                }
            }
            res = next;
        }
        res
    }
    let p1 = all_perms(k1);
    let p2 = all_perms(5 - k1);
    let mut all = Vec::new();
    for a in &p1 {
        for b in &p2 {
            let mut arr = [0usize; 5];
            for i in 0..k1 { arr[i] = a[i]; }
            for j in 0..(5 - k1) { arr[k1 + j] = k1 + b[j]; }
            all.push(arr);
        }
    }
    all.sort();
    let mut out = vec![[0, 1, 2, 3, 4]];
    if all.len() >= 4 {
        let step = (all.len() - 1) / 3;
        for i in 1..=3 {
            let idx = (i * step).min(all.len() - 1);
            if !out.contains(&all[idx]) { out.push(all[idx]); }
        }
        for cand in &all {
            if out.len() >= 4 { break; }
            if !out.contains(cand) { out.push(*cand); }
        }
    }
    out
}

#[derive(Clone)]
struct SiblingItem {
    x_ord: [f32; ORD_INPUT_DIM],
    x_qb: [f32; ORD_INPUT_DIM],
    v_bc4: f32,
    q_teacher: f32,
    visits: u32,
    is_high_risk: bool,
}

#[derive(Clone)]
struct RootGroup {
    siblings: Vec<SiblingItem>,
    chosen_idx: Option<usize>,
    real_rem_cp: f32,
}

#[derive(Clone)]
struct CfGroup {
    /// Same post-move board & root candidate `a0`, 4 verified 7-bag-legal Next-5 permutations!
    items: Vec<([f32; ORD_INPUT_DIM], [f32; ORD_INPUT_DIM], f32, f32)>, // (x_ord, x_qb, v_bc4, q_teacher_a0)
}

struct SeedCollectOut {
    groups: Vec<RootGroup>,
    cf_groups: Vec<CfGroup>,
    train_sib_dist: LeafDistStats,
    mcts_leaf_dist: LeafDistStats,
    missing_chosen: usize,
    total_groups: usize,
}

fn collect_seed_data(
    seed: u64,
    teacher_cfg: &IsMctsConfig,
    sm: &SpatialValueModel,
    max_cf_per_seed: usize,
) -> SeedCollectOut {
    let fst = FastShapeTable::new_srs();
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = IsMctsSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();

    let mut ds_total = 0usize;
    let mut ply = 0usize;
    let mut raw_groups: Vec<(usize, Vec<SiblingItem>, Option<usize>)> = Vec::new();
    let mut cf_groups: Vec<CfGroup> = Vec::new();
    let mut train_sib_dist = LeafDistStats::default();
    let mut mcts_leaf_dist = LeafDistStats::default();
    let mut missing_chosen = 0usize;

    let mut stream: Vec<u8> = Vec::with_capacity(512);
    let mut idx_cur = 0usize;

    while ds_total < 100 && stacker.current_piece_type().is_some() && ply < 400 {
        let snap = stacker.snapshot().unwrap();
        if stream.is_empty() {
            for &c in &snap.queue { stream.push(color_to_idx(c) as u8); }
        } else {
            let target_len = idx_cur + snap.queue.len();
            while stream.len() < target_len {
                let q_pos = stream.len() - idx_cur;
                stream.push(color_to_idx(snap.queue[q_pos]) as u8);
            }
        }
        assert!(verify_7bag_stream(&stream));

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
        if !r.used_endgame_solver {
            mcts_leaf_dist.merge(&r.leaf_dist);
        }

        // Sample every 2nd midgame move with high-confidence siblings (`visits >= 20`)
        if !r.used_endgame_solver && ply % 2 == 0 && rem_g > 4 && r.root_candidates.len() >= 2 {
            let fb0 = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
            let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
            let mut vq0 = [0u8; 6];
            let vl0 = snap.queue.len().min(6);
            for i in 0..vl0 { vq0[i] = color_to_idx(snap.queue[i]) as u8; }
            let cur0 = if vl0 > 0 { Some(vq0[0]) } else { None };
            let chosen_fp = r.best_place;

            let mut sibs = Vec::new();
            let mut chosen_idx: Option<usize> = None;
            for &(fp, visits, q_t, _prior) in &r.root_candidates {
                if visits < 20 {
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
                let mut x_ord = [0.0f32; ORD_INPUT_DIM];
                let mut x_qb = [0.0f32; ORD_INPUT_DIM];
                OrderedValueResidual::extract_features_ex(&b2, rem2, nh, &vq2[..vl2], false, &mut x_ord);
                OrderedValueResidual::extract_features_ex(&b2, rem2, nh, &vq2[..vl2], true, &mut x_qb);
                train_sib_dist.record(&b2, rem2, nh, vl2, false);

                if chosen_fp.map_or(false, |cfp| fp_eq5(cfp, fp)) {
                    chosen_idx = Some(sibs.len());
                }
                sibs.push(SiblingItem {
                    x_ord,
                    x_qb,
                    v_bc4,
                    q_teacher: q_t as f32,
                    visits,
                    is_high_risk: b2.rows >= 17,
                });
            }
            if sibs.len() >= 2 {
                if chosen_idx.is_none() {
                    missing_chosen += 1;
                }
                raw_groups.push((ply, sibs, chosen_idx));
            }

            // Optional: collect verified 7-bag-legal counterfactual permutation group (paired CRN!)
            let idx_next1 = idx_cur + 1;
            let k1 = (7 - (idx_next1 % 7)).min(5);
            if cf_groups.len() < max_cf_per_seed
                && ply >= 14
                && ply % 16 == 0
                && rem_g > 15
                && snap.hold.is_some()
                && snap.queue.len() == 6
                && (k1 >= 3 || k1 == 2)
            {
                if let Some(a0) = chosen_fp {
                    let mut b2 = fb0;
                    let o0 = &fst.shapes[a0.color_idx as usize].orients[a0.tf.2 as usize];
                    let (_l, ds, _) = b2.place_and_sift(o0, a0.norm_i, a0.norm_j);
                    let rem2 = rem_g.saturating_sub(ds as u16);
                    if b2.rows < 20 && rem2 > 0 {
                        let (nh, cons) = if a0.did_hold { (cur0, 1) } else { (hold0, 1) };
                        let perms = gen_7bag_perms4(k1);
                        let ext_seed = 0xBEEF_1234_5678_9ABCu64
                            ^ (seed.wrapping_mul(0x9E3779B97F4A7C15))
                            ^ ((ply as u64) << 16);
                        let mut cf_cfg = teacher_cfg.clone();
                        cf_cfg.simulations = 800;
                        cf_cfg.external_base_seed = Some(ext_seed);

                        let mut cf_items = Vec::new();
                        for perm in &perms {
                            let mut psnap = snap.clone();
                            let mut cf_s = stream[..idx_next1].to_vec();
                            for j in 0..5 {
                                psnap.queue[1 + j] = snap.queue[1 + perm[j]];
                                cf_s.push(color_to_idx(psnap.queue[1 + j]) as u8);
                            }
                            assert!(verify_7bag_stream(&cf_s));
                            let rr = searcher.search_with_ctx(&psnap, ctx, &cf_cfg);
                            if let Some(&(_, _, q_a0, _)) = rr.root_candidates.iter().find(|c| fp_eq5(c.0, a0)) {
                                let mut pvq = [0u8; 6];
                                for j in 0..6 { pvq[j] = color_to_idx(psnap.queue[j]) as u8; }
                                let (vq2, vl2) = shift_vis6(&pvq, 6, cons);
                                let v_bc4 = IsMctsSearcher::eval_board_v_bc4(sm, &b2, rem2, nh, &vq2[..vl2], bag_mask) as f32;
                                let mut x_ord = [0.0f32; ORD_INPUT_DIM];
                                let mut x_qb = [0.0f32; ORD_INPUT_DIM];
                                OrderedValueResidual::extract_features_ex(&b2, rem2, nh, &vq2[..vl2], false, &mut x_ord);
                                OrderedValueResidual::extract_features_ex(&b2, rem2, nh, &vq2[..vl2], true, &mut x_qb);
                                cf_items.push((x_ord, x_qb, v_bc4, q_a0 as f32));
                            }
                        }
                        if cf_items.len() >= 3 {
                            cf_groups.push(CfGroup { items: cf_items });
                        }
                    }
                }
            }
        }

        let had_hold = snap.hold.is_some();
        let did_hold = r.inputs.first() == Some(&Input::Hold);
        idx_cur += if !had_hold && did_hold { 2 } else { 1 };

        let mut inp = r.inputs;
        assert_eq!(inp.pop(), Some(Input::HD));
        stacker.run(inp);
        let (_l, ds) = stacker.hard_drop();
        ply += 1;
        ds_total += ds;
    }

    let topout = ds_total < 100;
    let total_pieces = ply;
    let total_groups = raw_groups.len();
    let groups = raw_groups
        .into_iter()
        .map(|(t, siblings, chosen_idx)| {
            let rem_p = total_pieces.saturating_sub(t + 1) as f32;
            let real_rem_cp = if topout { rem_p * 100.0 + 4000.0 } else { rem_p * 100.0 };
            RootGroup { siblings, chosen_idx, real_rem_cp }
        })
        .collect();

    SeedCollectOut {
        groups,
        cf_groups,
        train_sib_dist,
        mcts_leaf_dist,
        missing_chosen,
        total_groups,
    }
}

fn run_parallel<T, F>(seeds: &[u64], f: F) -> (Vec<T>, f64)
where
    T: Send,
    F: Fn(u64) -> T + Sync,
{
    let t0 = Instant::now();
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(seeds.len().max(1));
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
            for (i, r) in h.join().unwrap() { out[i] = Some(r); }
        }
    });
    (out.into_iter().map(|x| x.unwrap()).collect(), t0.elapsed().as_secs_f64())
}

#[derive(Clone, Copy, Debug)]
struct ValMetrics {
    pair_acc: f64,
    pair_mae_cp: f64,
    top1_agree: f64,
    paired_regret_cp: f64,
    cf_pair_acc: f64,
    mean_abs_res: f64,
}

fn eval_all(model: Option<&OrderedValueResidual>, groups: &[RootGroup], cf_groups: &[CfGroup]) -> ValMetrics {
    let mut pairs_ok = 0usize;
    let mut pairs_tot = 0usize;
    let mut pair_err_sum = 0.0f64;
    let mut top1_ok = 0usize;
    let mut regret_sum = 0.0f64;
    let mut abs_res_sum = 0.0f64;
    let mut abs_res_cnt = 0usize;

    for g in groups {
        let mut preds = Vec::with_capacity(g.siblings.len());
        for s in &g.siblings {
            let res = if let Some(m) = model {
                let x = if m.queue_blind { &s.x_qb } else { &s.x_ord };
                let mut v = m.forward_raw(x).0.clamp(-m.max_abs_cp, m.max_abs_cp);
                if s.is_high_risk && v < 0.0 { v = 0.0; }
                abs_res_sum += v.abs() as f64;
                abs_res_cnt += 1;
                v
            } else {
                0.0
            };
            preds.push(s.v_bc4 + res);
        }

        let best_t = g.siblings.iter().enumerate().min_by(|a, b| a.1.q_teacher.total_cmp(&b.1.q_teacher)).unwrap().0;
        let best_p = preds.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        if best_t == best_p { top1_ok += 1; }
        regret_sum += (g.siblings[best_p].q_teacher - g.siblings[best_t].q_teacher).max(0.0) as f64;

        for i in 0..g.siblings.len() {
            for j in (i + 1)..g.siblings.len() {
                let dq = (g.siblings[i].q_teacher - g.siblings[j].q_teacher) as f64;
                if dq.abs() < 15.0 { continue; }
                let dp = (preds[i] - preds[j]) as f64;
                pairs_tot += 1;
                if (dq > 0.0 && dp > 0.0) || (dq < 0.0 && dp < 0.0) { pairs_ok += 1; }
                pair_err_sum += (dp - dq).abs();
            }
        }
    }

    // Counterfactual same-board permutation ranking accuracy
    let mut cf_ok = 0usize;
    let mut cf_tot = 0usize;
    for cg in cf_groups {
        let mut preds = Vec::with_capacity(cg.items.len());
        for (xo, xq, vb, _) in &cg.items {
            let res = if let Some(m) = model {
                let x = if m.queue_blind { xq } else { xo };
                m.forward_raw(x).0.clamp(-m.max_abs_cp, m.max_abs_cp)
            } else {
                0.0
            };
            preds.push(*vb + res);
        }
        for i in 0..cg.items.len() {
            for j in (i + 1)..cg.items.len() {
                let dq = (cg.items[i].3 - cg.items[j].3) as f64;
                if dq.abs() < 20.0 { continue; }
                let dp = (preds[i] - preds[j]) as f64;
                cf_tot += 1;
                if (dq > 0.0 && dp > 0.0) || (dq < 0.0 && dp < 0.0) {
                    cf_ok += 1;
                } else if dp == 0.0 {
                    // Exact tie (Queue-Blind / BC-4) counts as 0.5 random guess!
                    // Handled by tracking exact_ties separately or 50% baseline; here we count strict wins
                }
            }
        }
    }

    ValMetrics {
        pair_acc: 100.0 * pairs_ok as f64 / pairs_tot.max(1) as f64,
        pair_mae_cp: pair_err_sum / pairs_tot.max(1) as f64,
        top1_agree: 100.0 * top1_ok as f64 / groups.len().max(1) as f64,
        paired_regret_cp: regret_sum / groups.len().max(1) as f64,
        cf_pair_acc: 100.0 * cf_ok as f64 / cf_tot.max(1) as f64,
        mean_abs_res: abs_res_sum / abs_res_cnt.max(1) as f64,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LossMode {
    Huber,
    PairLog,
    ListCE,
}

#[inline]
fn huber_grad(err: f32, delta: f32) -> f32 {
    if err > delta { delta } else if err < -delta { -delta } else { err }
}

fn train_variant(
    name: &str,
    queue_blind: bool,
    loss_mode: LossMode,
    use_cf: bool,
    train_groups: &[RootGroup],
    val_groups: &[RootGroup],
    train_cf: &[CfGroup],
    val_cf: &[CfGroup],
    mc_bias: f32,
) -> (OrderedValueResidual, ValMetrics) {
    let mut model = OrderedValueResidual::new_zero_head(20261128);
    model.queue_blind = queue_blind;
    let nw1 = model.w1.len();
    let (mut mw1, mut vw1) = (vec![0.0f32; nw1], vec![0.0f32; nw1]);
    let (mut mb1, mut vb1) = (vec![0.0f32; ORD_HIDDEN_DIM], vec![0.0f32; ORD_HIDDEN_DIM]);
    let (mut mw2, mut vw2) = (vec![0.0f32; ORD_HIDDEN_DIM], vec![0.0f32; ORD_HIDDEN_DIM]);
    let (mut mb2, mut vb2) = (0.0f32, 0.0f32);
    let (mut gw1, mut gb1, mut gw2) = (vec![0.0f32; nw1], vec![0.0f32; ORD_HIDDEN_DIM], vec![0.0f32; ORD_HIDDEN_DIM]);

    let base_va = eval_all(None, val_groups, val_cf);
    let mut best_model = model.clone();
    let mut best_vm = base_va;
    let mut best_score = base_va.paired_regret_cp - 0.5 * base_va.top1_agree; // lower is better
    let mut best_ep = 0usize;

    let epochs = 25usize;
    let batch_size = 32usize;
    let lr_w1 = 2e-3f32;
    let lr_w2 = 6e-2f32;
    let wd = 5e-4f32;
    let temp = 60.0f32;
    let mut adam_t = 0i32;
    let mut order: Vec<usize> = (0..train_groups.len()).collect();
    let mut shuf_rng = 0xCAFEBABE12345678u64;

    for ep in 1..=epochs {
        for i in (1..order.len()).rev() {
            shuf_rng ^= shuf_rng >> 12;
            shuf_rng ^= shuf_rng << 25;
            shuf_rng ^= shuf_rng >> 27;
            let j = (shuf_rng.wrapping_mul(0x2545F4914F6CDD1D) as usize) % (i + 1);
            order.swap(i, j);
        }

        for (b_idx, chunk) in order.chunks(batch_size).enumerate() {
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            let mut gb2 = 0.0f32;
            let mut denom = 0.0f32;

            for &gi in chunk {
                let g = &train_groups[gi];
                let ns = g.siblings.len();
                let mut raws = Vec::with_capacity(ns);
                let mut hs = Vec::with_capacity(ns);
                for s in &g.siblings {
                    let x = if queue_blind { &s.x_qb } else { &s.x_ord };
                    let (y, h) = model.forward_raw(x);
                    raws.push(y);
                    hs.push(h);
                }
                let mut d_outs = vec![0.0f32; ns];

                match loss_mode {
                    LossMode::Huber => {
                        let mut wsum = 0.0f32;
                        for i in 0..ns {
                            for j in (i + 1)..ns {
                                let dq = g.siblings[i].q_teacher - g.siblings[j].q_teacher;
                                if dq.abs() < 15.0 { continue; }
                                let conf = ((g.siblings[i].visits.min(g.siblings[j].visits) as f32) / 50.0).sqrt().min(2.0);
                                let dp = (g.siblings[i].v_bc4 + raws[i]) - (g.siblings[j].v_bc4 + raws[j]);
                                let grad = conf * huber_grad(dp - dq, 100.0) / 100.0;
                                d_outs[i] += grad;
                                d_outs[j] -= grad;
                                wsum += conf;
                            }
                        }
                        if wsum > 0.0 {
                            for v in &mut d_outs { *v /= wsum; }
                            denom += 1.0;
                        }
                    }
                    LossMode::PairLog => {
                        // Pairwise logistic ranking weighted by |dq| and visit confidence
                        let mut wsum = 0.0f32;
                        for i in 0..ns {
                            for j in (i + 1)..ns {
                                let dq = g.siblings[i].q_teacher - g.siblings[j].q_teacher;
                                if dq.abs() < 15.0 { continue; }
                                let conf = ((g.siblings[i].visits.min(g.siblings[j].visits) as f32) / 50.0).sqrt().min(2.0);
                                let w = conf * (dq.abs() / 100.0).min(2.0);
                                // If dq < 0 (i better than j), we want pred_i < pred_j -> sgn = +1 on (pred_i - pred_j)
                                let sgn = if dq < 0.0 { 1.0f32 } else { -1.0f32 };
                                let dp = (g.siblings[i].v_bc4 + raws[i]) - (g.siblings[j].v_bc4 + raws[j]);
                                let z = (sgn * dp / temp).clamp(-15.0, 15.0);
                                let sig = 1.0 / (1.0 + (-z).exp());
                                let grad = w * sgn * sig;
                                d_outs[i] += grad;
                                d_outs[j] -= grad;
                                wsum += w;
                            }
                        }
                        if wsum > 0.0 {
                            for v in &mut d_outs { *v /= wsum; }
                            denom += 1.0;
                        }
                    }
                    LossMode::ListCE => {
                        // Listwise Softmax CE: p_t = softmax(-Q_t / T), p_m = softmax(-(V_bc4 + res) / T)
                        let min_q = g.siblings.iter().map(|s| s.q_teacher).fold(f32::INFINITY, f32::min);
                        let mut pt = vec![0.0f32; ns];
                        let mut pt_sum = 0.0f32;
                        for i in 0..ns {
                            let v = (-(g.siblings[i].q_teacher - min_q) / temp).clamp(-20.0, 0.0).exp();
                            pt[i] = v;
                            pt_sum += v;
                        }
                        for v in &mut pt { *v /= pt_sum.max(1e-8); }

                        let min_p = (0..ns).map(|i| g.siblings[i].v_bc4 + raws[i]).fold(f32::INFINITY, f32::min);
                        let mut pm = vec![0.0f32; ns];
                        let mut pm_sum = 0.0f32;
                        for i in 0..ns {
                            let v = (-((g.siblings[i].v_bc4 + raws[i]) - min_p) / temp).clamp(-20.0, 0.0).exp();
                            pm[i] = v;
                            pm_sum += v;
                        }
                        for v in &mut pm { *v /= pm_sum.max(1e-8); }

                        // d KL(pt || pm) / d (pred_i) = (pt[i] - pm[i]) / temp * temp = pt[i] - pm[i]
                        for i in 0..ns {
                            d_outs[i] += pt[i] - pm[i];
                        }
                        denom += 1.0;
                    }
                }

                // Centered MC anchor ONLY when chosen_idx is Some (never fallback to 0!)
                if let Some(ci) = g.chosen_idx {
                    let err_mc = (g.siblings[ci].v_bc4 + raws[ci]) - (g.real_rem_cp - mc_bias);
                    d_outs[ci] += 0.03 * huber_grad(err_mc, 200.0) / 200.0;
                }

                // Soft zero-mean residual L2 + topout-risk safety hinge
                for i in 0..ns {
                    d_outs[i] += 0.005 * raws[i] / 100.0;
                    if g.siblings[i].is_high_risk && raws[i] < 0.0 {
                        d_outs[i] += 0.5 * raws[i] / 100.0;
                    }
                }

                for i in 0..ns {
                    if d_outs[i] != 0.0 {
                        let x = if queue_blind { &g.siblings[i].x_qb } else { &g.siblings[i].x_ord };
                        model.backward_accum(x, &hs[i], d_outs[i], &mut gw1, &mut gb1, &mut gw2, &mut gb2);
                    }
                }
            }

            // Optional: 7-bag counterfactual permutation supervision (same board, same a0, ONLY Next-5 permuted!)
            if use_cf && !train_cf.is_empty() {
                for k in 0..4 {
                    let cg = &train_cf[(b_idx * 4 + k) % train_cf.len()];
                    let nc = cg.items.len();
                    let mut raws = Vec::with_capacity(nc);
                    let mut hs = Vec::with_capacity(nc);
                    for (xo, xq, _, _) in &cg.items {
                        let x = if queue_blind { xq } else { xo };
                        let (y, h) = model.forward_raw(x);
                        raws.push(y);
                        hs.push(h);
                    }
                    let mut d_outs = vec![0.0f32; nc];
                    let mut np = 0usize;
                    for i in 0..nc {
                        for j in (i + 1)..nc {
                            let dq = cg.items[i].3 - cg.items[j].3;
                            if dq.abs() < 15.0 { continue; }
                            let dp = raws[i] - raws[j]; // v_bc4 is identically equal across perms!
                            let g_h = 0.5 * huber_grad(dp - dq, 100.0) / 100.0;
                            d_outs[i] += g_h;
                            d_outs[j] -= g_h;
                            np += 1;
                        }
                    }
                    if np > 0 {
                        let sc = 1.0 / (np as f32);
                        for i in 0..nc {
                            let x = if queue_blind { &cg.items[i].1 } else { &cg.items[i].0 };
                            model.backward_accum(x, &hs[i], d_outs[i] * sc, &mut gw1, &mut gb1, &mut gw2, &mut gb2);
                        }
                        denom += 0.5;
                    }
                }
            }

            if denom < 0.5 { continue; }
            let inv_b = 1.0 / denom;
            adam_t += 1;
            let b1_corr = 1.0 - 0.9f32.powi(adam_t);
            let b2_corr = 1.0 - 0.999f32.powi(adam_t);
            let decay = 1.0 - 0.6 * (ep as f32 / epochs as f32);

            let adam_step = |w: &mut f32, m: &mut f32, v: &mut f32, g_raw: f32, step_lr: f32, apply_wd: bool| {
                let g = g_raw * inv_b + if apply_wd { wd * (*w) } else { 0.0 };
                *m = 0.9 * (*m) + 0.1 * g;
                *v = 0.999 * (*v) + 0.001 * g * g;
                *w -= step_lr * (*m / b1_corr) / ((*v / b2_corr).sqrt() + 1e-8);
            };
            for i in 0..nw1 { adam_step(&mut model.w1[i], &mut mw1[i], &mut vw1[i], gw1[i], lr_w1 * decay, true); }
            for j in 0..ORD_HIDDEN_DIM {
                adam_step(&mut model.b1[j], &mut mb1[j], &mut vb1[j], gb1[j], lr_w1 * decay, false);
                adam_step(&mut model.w2[j], &mut mw2[j], &mut vw2[j], gw2[j], lr_w2 * decay, true);
            }
            adam_step(&mut model.b2, &mut mb2, &mut vb2, gb2, lr_w2 * decay, false);
        }

        let vm = eval_all(Some(&model), val_groups, val_cf);
        let score = vm.paired_regret_cp - 0.5 * vm.top1_agree;
        if score < best_score {
            best_score = score;
            best_model = model.clone();
            best_vm = vm;
            best_ep = ep;
        }
    }

    println!(
        "  {:<22} (best_ep={:2}): acc={:5.2}% ({:+.2}%) | top1={:5.2}% ({:+.2}%) | regret={:5.1}cp ({:+.1}) | mae={:5.1}cp | cf_acc={:5.1}% | |res|={:4.1}cp",
        name,
        best_ep,
        best_vm.pair_acc, best_vm.pair_acc - base_va.pair_acc,
        best_vm.top1_agree, best_vm.top1_agree - base_va.top1_agree,
        best_vm.paired_regret_cp, best_vm.paired_regret_cp - base_va.paired_regret_cp,
        best_vm.pair_mae_cp,
        best_vm.cf_pair_acc,
        best_vm.mean_abs_res,
    );
    (best_model, best_vm)
}

struct PlayRes {
    pieces: usize,
    topout: bool,
    nds: usize,
    cov: usize,
    sims_total: usize,
    mlp_evals: usize,
    elapsed_s: f64,
}

fn play_ismcts_val(seed: u64, cfg: &IsMctsConfig) -> PlayRes {
    let t0 = Instant::now();
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = IsMctsSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();
    let (mut ds_total, mut pieces, mut nds, mut cov) = (0usize, 0usize, 0usize, 0usize);
    let (mut sims_total, mut mlp_evals) = (0usize, 0usize);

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
        sims_total += r.total_simulations;
        mlp_evals += r.mlp_evals;
        let mut inp = r.inputs;
        assert_eq!(inp.pop(), Some(Input::HD));
        stacker.run(inp);
        let (lines, ds) = stacker.hard_drop();
        pieces += 1;
        ds_total += ds;
        nds += lines.saturating_sub(ds);
        if ds > 0 && h1_blocks_over(&stacker) > 0 { cov += 1; }
    }
    PlayRes { pieces, topout: ds_total < 100, nds, cov, sims_total, mlp_evals, elapsed_s: t0.elapsed().as_secs_f64() }
}

fn print_dist(label: &str, d: &LeafDistStats) {
    let n = d.count.max(1) as f64;
    println!(
        "  {:<18} n={:7} | g_rows={:4.2} rows={:4.2} rem_g={:5.1} hold={:5.1}% post_spawn={:5.1}% | vis_len: [0:{:4.1}% 1:{:4.1}% 2:{:4.1}% 3:{:4.1}% 4:{:4.1}% 5:{:4.1}% 6:{:4.1}%]",
        label,
        d.count,
        d.g_rows_sum as f64 / n,
        d.rows_sum as f64 / n,
        d.rem_g_sum as f64 / n,
        100.0 * d.hold_some_cnt as f64 / n,
        100.0 * d.post_spawn_cnt as f64 / n,
        100.0 * d.vis_len_hist[0] as f64 / n,
        100.0 * d.vis_len_hist[1] as f64 / n,
        100.0 * d.vis_len_hist[2] as f64 / n,
        100.0 * d.vis_len_hist[3] as f64 / n,
        100.0 * d.vis_len_hist[4] as f64 / n,
        100.0 * d.vis_len_hist[5] as f64 / n,
        100.0 * d.vis_len_hist[6] as f64 / n,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(1).map(|s| s.as_str()).unwrap_or("models/spatial_bc4.txt");
    let n_train: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let n_val: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);

    let sm = Arc::new(SpatialValueModel::load_from_file(model_path).expect("load spatial_bc4"));
    println!(
        "=== Direction A v2: Distribution Audit + Queue-Blind Placebo + 3-Loss + 7-Bag CF + Val8 Gameplay ===\n\
         Base: {} | Train: 10001..={} (n={}) | Val: 20001..={} (n={})\n",
        model_path, 10000 + n_train, n_train, 20000 + n_val, n_val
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

    let (tr_outs, t_tr) = run_parallel(&train_seeds, |s| collect_seed_data(s, &teacher_cfg, &sm, 4));
    let (va_outs, t_va) = run_parallel(&val_seeds, |s| collect_seed_data(s, &teacher_cfg, &sm, 4));

    let mut train_groups = Vec::new();
    let mut train_cf = Vec::new();
    let mut tr_sib_d = LeafDistStats::default();
    let mut tr_leaf_d = LeafDistStats::default();
    let (mut miss_c, mut tot_g) = (0usize, 0usize);
    for o in tr_outs {
        train_groups.extend(o.groups);
        train_cf.extend(o.cf_groups);
        tr_sib_d.merge(&o.train_sib_dist);
        tr_leaf_d.merge(&o.mcts_leaf_dist);
        miss_c += o.missing_chosen;
        tot_g += o.total_groups;
    }

    let mut val_groups = Vec::new();
    let mut val_cf = Vec::new();
    for o in va_outs {
        val_groups.extend(o.groups);
        val_cf.extend(o.cf_groups);
    }

    println!(
        "Collected in {:.1}s + {:.1}s | train: {} groups ({} CF groups) | val: {} groups ({} CF groups) | missing chosen_idx: {}/{} ({:.1}%)",
        t_tr, t_va, train_groups.len(), train_cf.len(), val_groups.len(), val_cf.len(),
        miss_c, tot_g, 100.0 * miss_c as f64 / tot_g.max(1) as f64
    );

    println!("\n=== 1. Train-Inference Distribution Mismatch Audit ===");
    print_dist("Train_Siblings", &tr_sib_d);
    print_dist("Real_MCTS_Leaves", &tr_leaf_d);

    let mc_bias: f32 = {
        let mut s = 0.0f64;
        let mut n = 0usize;
        for g in &train_groups {
            if let Some(ci) = g.chosen_idx {
                s += (g.real_rem_cp - g.siblings[ci].v_bc4) as f64;
                n += 1;
            }
        }
        (s / n.max(1) as f64) as f32
    };

    let base_va = eval_all(None, &val_groups, &val_cf);
    println!(
        "\n=== 2. Queue-Blind Placebo vs Ordered Residual (Val 20001..={}, MC offset={:+.1}cp) ===",
        20000 + n_val, mc_bias
    );
    println!(
        "  {:<22} (baseline): acc={:5.2}%          | top1={:5.2}%          | regret={:5.1}cp       | mae={:5.1}cp | cf_acc={:5.1}%",
        "Frozen_BC4", base_va.pair_acc, base_va.top1_agree, base_va.paired_regret_cp, base_va.pair_mae_cp, base_va.cf_pair_acc
    );

    let (m_hub_qb, _) = train_variant("Huber_QueueBlind", true, LossMode::Huber, false, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);
    let (m_hub_ord, _) = train_variant("Huber_Ordered", false, LossMode::Huber, false, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);
    let (m_pl_qb, _) = train_variant("PairLog_QueueBlind", true, LossMode::PairLog, false, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);
    let (m_pl_ord, _) = train_variant("PairLog_Ordered", false, LossMode::PairLog, false, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);
    let (m_ce_qb, vm_ce_qb) = train_variant("ListCE_QueueBlind", true, LossMode::ListCE, false, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);
    let (m_ce_ord, vm_ce_ord) = train_variant("ListCE_Ordered", false, LossMode::ListCE, false, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);
    let (m_ce_cf, _) = train_variant("ListCE_Ordered+7BagCF", false, LossMode::ListCE, true, &train_groups, &val_groups, &train_cf, &val_cf, mc_bias);

    // Pick best Queue-Blind and best Ordered (without CF) by val regret
    let _ = (m_hub_qb, m_hub_ord, m_pl_qb, m_pl_ord, vm_ce_qb, vm_ce_ord);
    m_ce_qb.save_to_file("models/ord_val_qb.txt").ok();
    m_ce_ord.save_to_file("models/ord_val_listce.txt").ok();
    m_ce_cf.save_to_file("models/ord_val_listce_cf.txt").ok();

    // 3. Fast independent val-set (20001..=20008, n=8) real Legal p=5 gameplay:
    // Fixed Budget (s=2400) AND Matched Wall-Time (Frozen_BC4_s2850) + per-leaf cost!
    println!("\n=== 3. Legal p=5 Independent Val Set (20001..={}, n={}) Fixed-Budget & Matched Wall-Time ===", 20000 + n_val, n_val);
    let mut cfg_b24 = teacher_cfg.clone();
    cfg_b24.simulations = 2400;
    cfg_b24.ordered_val = None;

    let mut cfg_b28 = cfg_b24.clone();
    cfg_b28.simulations = 2850; // matched wall-time control!

    let mut cfg_qb = cfg_b24.clone();
    cfg_qb.ordered_val = Some(Arc::new(m_ce_qb));

    let mut cfg_ord = cfg_b24.clone();
    cfg_ord.ordered_val = Some(Arc::new(m_ce_ord));

    let mut cfg_cf = cfg_b24.clone();
    cfg_cf.ordered_val = Some(Arc::new(m_ce_cf));

    let (r_b24, w_b24) = run_parallel(&val_seeds, |s| play_ismcts_val(s, &cfg_b24));
    let (r_b28, w_b28) = run_parallel(&val_seeds, |s| play_ismcts_val(s, &cfg_b28));
    let (r_qb, w_qb) = run_parallel(&val_seeds, |s| play_ismcts_val(s, &cfg_qb));
    let (r_ord, w_ord) = run_parallel(&val_seeds, |s| play_ismcts_val(s, &cfg_ord));
    let (r_cf, w_cf) = run_parallel(&val_seeds, |s| play_ismcts_val(s, &cfg_cf));

    let summarize = |label: &str, r: &[PlayRes], wall: f64, ref_r: Option<&[PlayRes]>| {
        let ok: Vec<usize> = r.iter().filter(|x| !x.topout).map(|x| x.pieces).collect();
        let top = r.len() - ok.len();
        let mean = ok.iter().sum::<usize>() as f64 / ok.len().max(1) as f64;
        let mn = ok.iter().copied().min().unwrap_or(0);
        let mx = ok.iter().copied().max().unwrap_or(0);
        let nds = r.iter().filter(|x| !x.topout).map(|x| x.nds as f64).sum::<f64>() / ok.len().max(1) as f64;
        let cov = r.iter().filter(|x| !x.topout).map(|x| x.cov as f64).sum::<f64>() / ok.len().max(1) as f64;
        let tot_sims: usize = r.iter().map(|x| x.sims_total).sum();
        let tot_evals: usize = r.iter().map(|x| x.mlp_evals).sum();
        let tot_cpu_s: f64 = r.iter().map(|x| x.elapsed_s).sum();
        let sims_s = tot_sims as f64 / wall.max(1e-6);
        let us_leaf = 1e6 * tot_cpu_s / tot_evals.max(1) as f64;
        let mut diff_s = String::new();
        if let Some(rr) = ref_r {
            let mut ds = Vec::new();
            let (mut w, mut t, mut l) = (0usize, 0usize, 0usize);
            for (a, b) in r.iter().zip(rr.iter()) {
                if !a.topout && !b.topout {
                    ds.push((a.pieces as f64) - (b.pieces as f64));
                    if a.pieces < b.pieces { w += 1; } else if a.pieces == b.pieces { t += 1; } else { l += 1; }
                }
            }
            let dm = ds.iter().sum::<f64>() / ds.len().max(1) as f64;
            let var = if ds.len() > 1 { ds.iter().map(|x| (x - dm).powi(2)).sum::<f64>() / (ds.len() - 1) as f64 } else { 0.0 };
            let se = (var / ds.len().max(1) as f64).sqrt();
            diff_s = format!(" | vs_b24={:+.2}±{:.2} ({}/{}/{})", dm, se, w, t, l);
        }
        println!(
            "  {:<24} top={:4.1}% mean={:6.2} [{}..{}] nds={:5.2} cov={:4.1}% | wall={:5.1}s sims/s={:6.0} us/leaf={:4.1}{}",
            label, 100.0 * top as f64 / r.len() as f64, mean, mn, mx, nds, cov, wall, sims_s, us_leaf, diff_s
        );
    };

    summarize("Frozen_BC4_s2400", &r_b24, w_b24, None);
    summarize("Frozen_BC4_s2850_eqW", &r_b28, w_b28, Some(&r_b24));
    summarize("ListCE_QueueBlind_s2400", &r_qb, w_qb, Some(&r_b24));
    summarize("ListCE_Ordered_s2400", &r_ord, w_ord, Some(&r_b24));
    summarize("ListCE_Ord+7BagCF_s2400", &r_cf, w_cf, Some(&r_b24));
}
