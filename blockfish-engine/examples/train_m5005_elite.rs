use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlaceGen, FastShapeTable},
        spatial_val::{
            extract_spatial_features_ex, SpatialValueModel, DENSE_DIM, SPARSE_DIM, SPATIAL_H1,
            SPATIAL_H2,
        },
        BagTracker, GameContext, IsMctsConfig, IsMctsSearcher,
    },
    Input, StackerExt as _,
};
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const TRAIN_H1: usize = 64;
const TRAIN_H2: usize = 32;

#[derive(Deserialize)]
struct ReplayFile {
    record: ReplayRecord,
    moves: Vec<ReplayMove>,
}

#[derive(Deserialize)]
struct ReplayRecord {
    seed: u64,
    pieces: usize,
    completed_100l: bool,
}

#[derive(Deserialize)]
struct ReplayMove {
    did_hold: bool,
    inputs: Vec<String>,
}

fn parse_input(s: &str) -> Option<Input> {
    match s {
        "Left" => Some(Input::Left),
        "Right" => Some(Input::Right),
        "CW" => Some(Input::CW),
        "CCW" => Some(Input::CCW),
        "SD" => Some(Input::SD),
        "HD" => Some(Input::HD),
        "Hold" => Some(Input::Hold),
        _ => None,
    }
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

#[inline]
fn avail_mask_from_vis(hold: Option<u8>, vis_q: &[u8], bag_mask: u8) -> u8 {
    let mut m = 0u8;
    if let Some(h) = hold {
        m |= 1u8 << h;
    }
    for &p in vis_q.iter().take(3) {
        m |= 1u8 << p;
    }
    if vis_q.len() < 3 {
        m |= bag_mask;
    }
    m
}

struct CandFeat {
    active: Vec<u16>,
    dense: [f32; DENSE_DIM],
    bc4_v: f32,
}

struct StateGroup {
    game_id: usize,
    weight: f32,
    chosen_idx: usize,
    cands: Vec<CandFeat>,
}

struct GradBuf {
    lin_sparse: Vec<f32>,
    lin_dense: [f32; DENSE_DIM],
    w_sparse: Vec<[f32; TRAIN_H1]>,
    w_dense: [[f32; TRAIN_H1]; DENSE_DIM],
    b1: [f32; TRAIN_H1],
    w2: [[f32; TRAIN_H2]; TRAIN_H1],
    b2: [f32; TRAIN_H2],
    w3: [f32; TRAIN_H2],
    b3: f32,
}

impl GradBuf {
    fn new() -> Self {
        Self {
            lin_sparse: vec![0.0; SPARSE_DIM],
            lin_dense: [0.0; DENSE_DIM],
            w_sparse: vec![[0.0; TRAIN_H1]; SPARSE_DIM],
            w_dense: [[0.0; TRAIN_H1]; DENSE_DIM],
            b1: [0.0; TRAIN_H1],
            w2: [[0.0; TRAIN_H2]; TRAIN_H1],
            b2: [0.0; TRAIN_H2],
            w3: [0.0; TRAIN_H2],
            b3: 0.0,
        }
    }
    fn zero(&mut self) {
        self.lin_sparse.fill(0.0);
        self.lin_dense.fill(0.0);
        for r in &mut self.w_sparse { r.fill(0.0); }
        for r in &mut self.w_dense { r.fill(0.0); }
        self.b1.fill(0.0);
        for r in &mut self.w2 { r.fill(0.0); }
        self.b2.fill(0.0);
        self.w3.fill(0.0);
        self.b3 = 0.0;
    }
}

#[inline]
fn forward_cand(
    mdl: &SpatialValueModel,
    c: &CandFeat,
    z_out: &mut [f32; DENSE_DIM],
    a1_out: &mut [f32; SPATIAL_H1],
    a2_out: &mut [f32; SPATIAL_H2],
) -> (f32, f32) {
    let mut lin = mdl.lin_bias;
    for &b in &c.active {
        lin += mdl.lin_sparse[b as usize];
    }
    for j in 0..DENSE_DIM {
        let z = (c.dense[j] - mdl.dense_mean[j]) * mdl.dense_inv_std[j];
        z_out[j] = z;
        lin += mdl.lin_dense[j] * z;
    }
    let mut h1 = mdl.b1;
    for &b in &c.active {
        let row = &mdl.w_sparse[b as usize];
        for h in 0..TRAIN_H1 {
            h1[h] += row[h];
        }
    }
    for j in 0..DENSE_DIM {
        if j == 0 || j == 2 {
            continue;
        }
        let zm = z_out[j].clamp(-3.0, 3.0);
        if zm != 0.0 {
            let row = &mdl.w_dense[j];
            for h in 0..TRAIN_H1 {
                h1[h] += zm * row[h];
            }
        }
    }
    let mut h2 = mdl.b2;
    for h in 0..TRAIN_H1 {
        let a1 = h1[h].clamp(0.0, 6.0);
        a1_out[h] = a1;
        if a1 > 0.0 {
            let row = &mdl.w2[h];
            for k in 0..TRAIN_H2 {
                h2[k] += a1 * row[k];
            }
        }
    }
    let mut raw_mlp = mdl.b3;
    for k in 0..TRAIN_H2 {
        let a2 = h2[k].clamp(0.0, 6.0);
        a2_out[k] = a2;
        if a2 > 0.0 {
            raw_mlp += a2 * mdl.w3[k];
        }
    }
    let mlp_sat = raw_mlp / (1.0 + raw_mlp.abs() / 5.0);
    (lin + mlp_sat, raw_mlp)
}

#[inline]
fn backward_cand(
    mdl: &SpatialValueModel,
    c: &CandFeat,
    z: &[f32; DENSE_DIM],
    a1: &[f32; SPATIAL_H1],
    a2: &[f32; SPATIAL_H2],
    raw_mlp: f32,
    d_out: f32,
    g: &mut GradBuf,
) {
    if d_out == 0.0 {
        return;
    }
    for &b in &c.active {
        g.lin_sparse[b as usize] += d_out;
    }
    for j in 0..DENSE_DIM {
        if j != 2 {
            g.lin_dense[j] += d_out * z[j];
        }
    }
    let denom = 1.0 + raw_mlp.abs() / 5.0;
    let d_mlp = d_out / (denom * denom);
    g.b3 += d_mlp;
    let mut d_h2 = [0.0f32; TRAIN_H2];
    for k in 0..TRAIN_H2 {
        if a2[k] > 0.0 {
            g.w3[k] += d_mlp * a2[k];
            if a2[k] < 6.0 {
                let dk = d_mlp * mdl.w3[k];
                d_h2[k] = dk;
                g.b2[k] += dk;
            }
        }
    }
    for h in 0..TRAIN_H1 {
        if a1[h] > 0.0 {
            let mut dh = 0.0f32;
            let row = &mdl.w2[h];
            let grow = &mut g.w2[h];
            for k in 0..TRAIN_H2 {
                let dk = d_h2[k];
                if dk != 0.0 {
                    grow[k] += dk * a1[h];
                    dh += dk * row[k];
                }
            }
            if a1[h] < 6.0 && dh != 0.0 {
                g.b1[h] += dh;
                for &b in &c.active {
                    g.w_sparse[b as usize][h] += dh;
                }
                for j in 0..DENSE_DIM {
                    if j == 0 || j == 2 {
                        continue;
                    }
                    let zm = z[j].clamp(-3.0, 3.0);
                    if zm != 0.0 {
                        g.w_dense[j][h] += dh * zm;
                    }
                }
            }
        }
    }
}

#[inline]
fn adam_step(
    w: &mut f32,
    w0: f32,
    grad: f32,
    m: &mut f32,
    v: &mut f32,
    lr: f32,
    anchor: f32,
    bc1: f32,
    bc2: f32,
) {
    let g_tot = grad + anchor * (*w - w0);
    *m = 0.9 * (*m) + 0.1 * g_tot;
    *v = 0.999 * (*v) + 0.001 * g_tot * g_tot;
    let mh = *m / bc1;
    let vh = *v / bc2;
    *w -= lr * mh / (vh.sqrt() + 1e-8);
}

fn apply_adam(
    mdl: &mut SpatialValueModel,
    init: &SpatialValueModel,
    g: &GradBuf,
    m: &mut GradBuf,
    v: &mut GradBuf,
    lr: f32,
    anchor: f32,
    step: usize,
) {
    let bc1 = 1.0 - 0.9f32.powi(step as i32);
    let bc2 = 1.0 - 0.999f32.powi(step as i32);
    for b in 0..SPARSE_DIM {
        adam_step(&mut mdl.lin_sparse[b], init.lin_sparse[b], g.lin_sparse[b], &mut m.lin_sparse[b], &mut v.lin_sparse[b], lr, anchor, bc1, bc2);
        for h in 0..TRAIN_H1 {
            adam_step(&mut mdl.w_sparse[b][h], init.w_sparse[b][h], g.w_sparse[b][h], &mut m.w_sparse[b][h], &mut v.w_sparse[b][h], lr, anchor, bc1, bc2);
        }
    }
    for j in 0..DENSE_DIM {
        if j != 2 {
            adam_step(&mut mdl.lin_dense[j], init.lin_dense[j], g.lin_dense[j], &mut m.lin_dense[j], &mut v.lin_dense[j], lr, anchor, bc1, bc2);
        }
        if j != 0 && j != 2 {
            for h in 0..TRAIN_H1 {
                adam_step(&mut mdl.w_dense[j][h], init.w_dense[j][h], g.w_dense[j][h], &mut m.w_dense[j][h], &mut v.w_dense[j][h], lr, anchor, bc1, bc2);
            }
        }
    }
    for h in 0..TRAIN_H1 {
        adam_step(&mut mdl.b1[h], init.b1[h], g.b1[h], &mut m.b1[h], &mut v.b1[h], lr, anchor, bc1, bc2);
        for k in 0..TRAIN_H2 {
            adam_step(&mut mdl.w2[h][k], init.w2[h][k], g.w2[h][k], &mut m.w2[h][k], &mut v.w2[h][k], lr, anchor, bc1, bc2);
        }
    }
    for k in 0..TRAIN_H2 {
        adam_step(&mut mdl.b2[k], init.b2[k], g.b2[k], &mut m.b2[k], &mut v.b2[k], lr, anchor, bc1, bc2);
        adam_step(&mut mdl.w3[k], init.w3[k], g.w3[k], &mut m.w3[k], &mut v.w3[k], lr, anchor, bc1, bc2);
    }
    adam_step(&mut mdl.b3, init.b3, g.b3, &mut m.b3, &mut v.b3, lr, anchor, bc1, bc2);
}

fn load_elite_dataset(
    replay_dir: &str,
    bc4: &SpatialValueModel,
) -> (Vec<StateGroup>, usize, usize) {
    let mut paths: Vec<PathBuf> = fs::read_dir(replay_dir)
        .expect("read replay_dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut active_buf = [0u16; SPARSE_DIM];
    let mut dense_buf = [0.0f32; DENSE_DIM];
    let mut z_buf = [0.0f32; DENSE_DIM];
    let mut a1_buf = [0.0f32; SPATIAL_H1];
    let mut a2_buf = [0.0f32; SPATIAL_H2];

    let mut groups = Vec::with_capacity(40_000);
    let mut games_ok = 0usize;
    let mut skipped_match = 0usize;

    for (gid, path) in paths.iter().enumerate() {
        let raw = fs::read_to_string(path).expect("read replay");
        let rf: ReplayFile = serde_json::from_str(&raw).expect("parse replay json");
        let seed = rf.record.seed;
        if !rf.record.completed_100l {
            continue;
        }
        // Strictly exclude held-out benchmark sets: 101..=105, dev20, test20
        if (101..=105).contains(&seed) || (30001..=30020).contains(&seed) || (40001..=40020).contains(&seed) {
            continue;
        }
        let mut game_cfg = BSConfig::default();
        game_cfg.garbage.total_lines = Some(100);
        game_cfg.prng_seed = Some(seed);
        let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
        let mut bag_tracker = BagTracker::new();

        let weight = ((184.0 - rf.record.pieces as f32).max(1.0) / 8.0).clamp(0.5, 2.5);
        let mut ds_total = 0usize;

        for mv in &rf.moves {
            let snap = match stacker.snapshot() {
                Some(s) => s,
                None => break,
            };
            let g_rows = garbage_rows(&stacker);
            let rem_g = 100usize.saturating_sub(ds_total) as u16;
            let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
            let root_board = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
            let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
            let vis_q: Vec<u8> = snap.queue.iter().take(6).map(|&c| color_to_idx(c) as u8).collect();

            // Apply exact replay inputs to stacker to get ground-truth afterstate
            let mut inputs: Vec<Input> = mv.inputs.iter().filter_map(|s| parse_input(s)).collect();
            let hd = inputs.pop();
            assert_eq!(hd, Some(Input::HD));
            stacker.run(inputs);
            let (lines_real, ds_real) = stacker.hard_drop();
            ds_total += ds_real;

            // Skip trivial endgame where exact solver decides
            if rem_g <= 7 && rem_g == g_rows {
                continue;
            }
            let cur0 = vis_q.first().copied();
            let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };
            pgen.generate_for_state(&fst, &root_board, cur0, c_h0, &mut places);
            if places.len() < 2 {
                continue;
            }

            // Compute exact ground-truth pre-spawn board by matching place_and_sift against post-move stacker?
            // Note: stacker.hard_drop() already spawned new garbage rows; match top stack rows above garbage!
            let after_g_real = garbage_rows(&stacker);
            let after_board_real = FastBoard::from_basic_matrix(&stacker.snapshot().map(|s| s.matrix).unwrap_or_else(|| snap.matrix.clone()), after_g_real);
            let real_stack_rows = after_board_real.rows.saturating_sub(after_board_real.garbage_rows);

            let mut chosen_idx: Option<usize> = None;
            let mut cands: Vec<CandFeat> = Vec::with_capacity(places.len());
            for (pi, &fp) in places.iter().enumerate() {
                let mut b2 = root_board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                let rem2 = rem_g.saturating_sub(ds2 as u16);

                if chosen_idx.is_none()
                    && fp.did_hold == mv.did_hold
                    && l2 as usize == lines_real
                    && ds2 as usize == ds_real
                {
                    let b2_stack_rows = b2.rows.saturating_sub(b2.garbage_rows);
                    if b2_stack_rows == real_stack_rows {
                        let mut ok = true;
                        for rr in 0..(b2_stack_rows as usize) {
                            if (b2.data[b2.garbage_rows as usize + rr] & 0x3FF)
                                != (after_board_real.data[after_board_real.garbage_rows as usize + rr] & 0x3FF)
                            {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            chosen_idx = Some(pi);
                        }
                    }
                }

                let (held2, q_start) = if hold0.is_some() {
                    if fp.did_hold { (cur0, 1usize) } else { (hold0, 1usize) }
                } else if fp.did_hold {
                    (cur0, 2usize)
                } else {
                    (None, 1usize)
                };
                let rem_vis = if q_start < vis_q.len() { &vis_q[q_start..] } else { &[] };
                let in_hand2 = held2.or_else(|| rem_vis.first().copied());
                let avail2 = avail_mask_from_vis(held2, rem_vis, bag_mask);
                let n_act = extract_spatial_features_ex(&b2, rem2, in_hand2, avail2, false, &mut active_buf, &mut dense_buf);
                let cf_tmp = CandFeat {
                    active: active_buf[..n_act].to_vec(),
                    dense: dense_buf,
                    bc4_v: 0.0,
                };
                let (v0, _) = forward_cand(bc4, &cf_tmp, &mut z_buf, &mut a1_buf, &mut a2_buf);
                cands.push(CandFeat {
                    active: cf_tmp.active,
                    dense: cf_tmp.dense,
                    bc4_v: v0,
                });
            }

            if let Some(ci) = chosen_idx {
                groups.push(StateGroup {
                    game_id: gid,
                    weight,
                    chosen_idx: ci,
                    cands,
                });
            } else {
                skipped_match += 1;
            }
        }
        games_ok += 1;
    }
    (groups, games_ok, skipped_match)
}

fn eval_val_set(mdl: &SpatialValueModel, val: &[&StateGroup], tau: f32) -> (f64, f64, f64) {
    let mut z = [0.0f32; DENSE_DIM];
    let mut a1 = [0.0f32; SPATIAL_H1];
    let mut a2 = [0.0f32; SPATIAL_H2];
    let mut ce_sum = 0.0f64;
    let mut top1_ok = 0usize;
    let mut v_drift_sq = 0.0f64;
    let mut v_cnt = 0usize;

    for g in val {
        let mut logits = Vec::with_capacity(g.cands.len());
        let mut best_i = 0usize;
        let mut best_v = f32::INFINITY;
        for (i, c) in g.cands.iter().enumerate() {
            let (v, _) = forward_cand(mdl, c, &mut z, &mut a1, &mut a2);
            if v < best_v {
                best_v = v;
                best_i = i;
            }
            let dv = (v - c.bc4_v) as f64;
            v_drift_sq += dv * dv;
            v_cnt += 1;
            logits.push(-v / tau);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f32 = logits.iter().map(|&l| (l - max_l).exp()).sum();
        let log_p = logits[g.chosen_idx] - max_l - sum_e.ln();
        ce_sum += (-log_p) as f64;
        if best_i == g.chosen_idx {
            top1_ok += 1;
        }
    }
    let n = val.len().max(1) as f64;
    (ce_sum / n, 100.0 * top1_ok as f64 / n, (v_drift_sq / v_cnt.max(1) as f64).sqrt())
}

fn eval_live_dev20(mdl: &SpatialValueModel, sims: usize) -> (f64, usize, usize, usize, f64) {
    let mut m = mdl.clone();
    m.prepare_fast();
    let mut cfg = IsMctsConfig::default();
    cfg.spatial_model = Some(Arc::new(m));
    cfg.simulations = sims;
    cfg.max_depth = 12;
    cfg.split_tail_preview = false;
    cfg.steady_g4 = true;
    cfg.use_endgame_solver = true;
    cfg.use_transposition = true;
    cfg.dag_propagate_parents = true;
    cfg.cpw_alpha = 0.0;

    let seeds: Vec<u64> = (30001..=30020).collect();
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(seeds.len());
    let chunk_sz = (seeds.len() + n_threads - 1) / n_threads;
    let res: Vec<(usize, usize, bool)> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds.chunks(chunk_sz).map(|sl| {
            let c_ref = &cfg;
            sc.spawn(move || {
                sl.iter().map(|&seed| {
                    let mut gc = BSConfig::default();
                    gc.garbage.total_lines = Some(100);
                    gc.prng_seed = Some(seed);
                    let mut st = Stacker::new(Ruleset::guideline().into(), gc);
                    let mut sr = IsMctsSearcher::new_srs();
                    let mut bt = BagTracker::new();
                    let mut ds_tot = 0usize;
                    let mut nds_tot = 0usize;
                    let mut moves = 0usize;
                    while ds_tot < 100 && st.current_piece_type().is_some() {
                        let snap = match st.snapshot() { Some(s) => s, None => break };
                        let gr = garbage_rows(&st);
                        let rg = 100usize.saturating_sub(ds_tot) as u16;
                        let bm = bt.observe(snap.hold, &snap.queue);
                        let ctx = GameContext { garbage_rows: Some(gr), remaining_garbage: Some(rg), next_bag_mask: Some(bm) };
                        let r = sr.search_with_ctx(&snap, ctx, c_ref);
                        if r.inputs.is_empty() { break; }
                        let mut inp = r.inputs;
                        assert_eq!(inp.pop(), Some(Input::HD));
                        st.run(inp);
                        let (l, d) = st.hard_drop();
                        ds_tot += d;
                        nds_tot += l.saturating_sub(d);
                        moves += 1;
                        if moves >= 320 { break; }
                    }
                    (moves, nds_tot, ds_tot < 100)
                }).collect::<Vec<_>>()
            })
        }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let tops = res.iter().filter(|r| r.2).count();
    let mut ok: Vec<usize> = res.iter().filter(|r| !r.2).map(|r| r.0).collect();
    ok.sort_unstable();
    let mean = ok.iter().sum::<usize>() as f64 / ok.len().max(1) as f64;
    let nds = res.iter().filter(|r| !r.2).map(|r| r.1).sum::<usize>() as f64 / ok.len().max(1) as f64;
    let mn = ok.first().copied().unwrap_or(999);
    let p10 = if ok.is_empty() { 999 } else { ok[(ok.len() / 10).min(ok.len() - 1)] };
    (mean, mn, p10, tops, nds)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let replay_dir = args.get(1).expect("usage: train_m5005_elite <replay_dir> <out_model> [epochs] [lr] [val_pres]");
    let out_model = args.get(2).cloned().unwrap_or_else(|| "models/spatial_m5005_elite.txt".to_string());
    let epochs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let lr: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3e-4);
    let val_pres: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.50);
    let tau: f32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.30);
    let anchor = 1e-3f32;

    let mut init_mdl = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    init_mdl.prepare_fast();
    let mut mdl = init_mdl.clone();

    let t0 = Instant::now();
    println!("=== train_m5005_elite: Pure Legal p=5 Elite FullMLP Distillation ===");
    println!("Loading replays from {replay_dir} (excluding 101..=105, dev20, test20)...");
    let (groups, games_ok, skipped) = load_elite_dataset(replay_dir, &init_mdl);
    println!(
        "Loaded {} states from {} elite games (skipped_match={}, wall={:.1}s)",
        groups.len(),
        games_ok,
        skipped,
        t0.elapsed().as_secs_f64()
    );

    let mut train_idx: Vec<usize> = Vec::new();
    let mut val_idx: Vec<usize> = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        if g.game_id % 10 == 0 {
            val_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    let val_refs: Vec<&StateGroup> = val_idx.iter().map(|&i| &groups[i]).collect();
    println!("Split: train={} states | val={} states | epochs={} lr={} val_pres={} anchor={}",
        train_idx.len(), val_refs.len(), epochs, lr, val_pres, anchor);

    let (ce0, t10, dr0) = eval_val_set(&mdl, &val_refs, tau);
    let tv0 = Instant::now();
    let (m0, mn0, p10_0, top0, nds0) = eval_live_dev20(&mdl, 400);
    println!(
        "Ep 0 BASE | val_ce={ce0:.4} top1={t10:.2}% v_drift={dr0:.3} | dev20@s400: mean={m0:.2} min={mn0} P10={p10_0} top={top0} nds={nds0:.2} ({:.1}s)",
        tv0.elapsed().as_secs_f64()
    );

    let mut best_dev_mean = m0;
    let mut gbuf = GradBuf::new();
    let mut mbuf = GradBuf::new();
    let mut vbuf = GradBuf::new();
    let mut adam_t = 0usize;
    let mut z = [0.0f32; DENSE_DIM];
    let mut a1 = [0.0f32; SPATIAL_H1];
    let mut a2 = [0.0f32; SPATIAL_H2];

    let mut rng = 0x5005_161_BEEFu64;
    let bs = 64usize;

    for ep in 1..=epochs {
        let te = Instant::now();
        // Fisher-Yates shuffle train_idx
        for i in (1..train_idx.len()).rev() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (rng as usize) % (i + 1);
            train_idx.swap(i, j);
        }

        let mut tr_ce_sum = 0.0f64;
        for chunk in train_idx.chunks(bs) {
            gbuf.zero();
            let inv_b = 1.0 / chunk.len() as f32;
            for &idx in chunk {
                let g = &groups[idx];
                let k_len = g.cands.len();
                let mut vs = Vec::with_capacity(k_len);
                let mut raw_mlps = Vec::with_capacity(k_len);
                let mut zs = Vec::with_capacity(k_len);
                let mut a1s = Vec::with_capacity(k_len);
                let mut a2s = Vec::with_capacity(k_len);
                let mut max_l = f32::NEG_INFINITY;
                for c in &g.cands {
                    let (v, rm) = forward_cand(&mdl, c, &mut z, &mut a1, &mut a2);
                    let l = -v / tau;
                    if l > max_l { max_l = l; }
                    vs.push(v);
                    raw_mlps.push(rm);
                    zs.push(z);
                    a1s.push(a1);
                    a2s.push(a2);
                }
                let mut exps = Vec::with_capacity(k_len);
                let mut sum_e = 0.0f32;
                for &v in &vs {
                    let e = (-v / tau - max_l).exp();
                    exps.push(e);
                    sum_e += e;
                }
                let p_chosen = (exps[g.chosen_idx] / sum_e).max(1e-12);
                tr_ce_sum += (-p_chosen.ln()) as f64;

                let w_s = g.weight * inv_b;
                for i in 0..k_len {
                    let p_i = exps[i] / sum_e;
                    let target_i = if i == g.chosen_idx { 1.0 } else { 0.0 };
                    // d(CE)/d(v_i) = (target_i - p_i) / tau  (note: lower v_i => higher logit -v_i/tau!)
                    // Wait: L = -log(exp(-v_c/tau) / sum) = v_c/tau + log(sum exp(-v_i/tau))
                    // dL/dv_i = (target_i - p_i) / tau
                    let d_ce = (target_i - p_i) / tau;
                    let d_pres = 2.0 * val_pres * (vs[i] - g.cands[i].bc4_v) / (k_len as f32);
                    let d_out = w_s * (d_ce + d_pres);
                    backward_cand(&mdl, &g.cands[i], &zs[i], &a1s[i], &a2s[i], raw_mlps[i], d_out, &mut gbuf);
                }
            }
            adam_t += 1;
            apply_adam(&mut mdl, &init_mdl, &gbuf, &mut mbuf, &mut vbuf, lr, anchor, adam_t);
        }

        let (ce, t1, dr) = eval_val_set(&mdl, &val_refs, tau);
        let tv = Instant::now();
        let (dm, dmn, dp10, dtop, dnds) = eval_live_dev20(&mdl, 400);
        println!(
            "Ep {ep}/{epochs} | tr_ce={:.4} val_ce={ce:.4} top1={t1:.2}% v_drift={dr:.3} ({:.1}s) | dev20@s400: mean={dm:.2} min={dmn} P10={dp10} top={dtop} nds={dnds:.2} ({:.1}s)",
            tr_ce_sum / train_idx.len() as f64,
            te.elapsed().as_secs_f64(),
            tv.elapsed().as_secs_f64()
        );
        if dtop == 0 && dm < best_dev_mean {
            best_dev_mean = dm;
            let mut save_m = mdl.clone();
            save_m.prepare_fast();
            save_m.save_to_file(&out_model).expect("save elite model");
            println!("  >>> NEW BEST saved to {out_model} (dev20@s400 mean={best_dev_mean:.2}, min={dmn})!");
        }
    }
}
