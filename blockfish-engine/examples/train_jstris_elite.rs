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
    Color, Input, StackerExt as _,
};
use serde::Deserialize;
use std::convert::TryFrom;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const TRAIN_H1: usize = 64;
const TRAIN_H2: usize = 32;

#[derive(Deserialize)]
struct Placement {
    observable_at_turn_start: ObsStart,
    hold_used: bool,
    board_after_clear_before_garbage_ascii: Vec<String>,
    lines_cleared: usize,
    garbage_lines_cleared_on_turn: usize,
    garbage_height_before_lock: u16,
    garbage_height_after_clear: u16,
    lines_remaining_before: u16,
}

#[derive(Deserialize)]
struct ObsStart {
    active_piece: String,
    hold_piece: Option<String>,
    visible_previews: Vec<String>,
    board_ascii: Vec<String>,
}

fn parse_color(s: &str) -> Color {
    Color::try_from(s.chars().next().expect("non-empty color")).expect("valid color")
}

fn ascii_to_fast_board(rows_top_down: &[String], g_rows: u16) -> FastBoard {
    let mut b = FastBoard::empty();
    b.garbage_rows = g_rows as u8;
    let mut max_r = 0u8;
    for (idx, line) in rows_top_down.iter().enumerate() {
        let r = 19 - idx;
        let mut bits = 0xFC00u16;
        let mut any = false;
        for (c, ch) in line.chars().take(10).enumerate() {
            if ch != '.' {
                bits |= 1u16 << c;
                any = true;
            }
        }
        b.data[r] = bits;
        if any {
            max_r = max_r.max((r + 1) as u8);
        }
    }
    b.rows = max_r.max(g_rows as u8);
    b
}

fn boards_equal(a: &FastBoard, b: &FastBoard) -> bool {
    if a.rows != b.rows || a.garbage_rows != b.garbage_rows {
        return false;
    }
    for r in 0..(a.rows as usize) {
        if (a.data[r] & 0x3FF) != (b.data[r] & 0x3FF) {
            return false;
        }
    }
    true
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
    mc_rem_pcs: f32,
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

fn collect_placement_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_placement_files(&p, out);
            } else if p.file_name().and_then(|s| s.to_str()).map_or(false, |n| n == "placements.json" || n.ends_with(".placements.json")) {
                out.push(p);
            }
        }
    }
}

fn load_jstris_dataset(dir: &str, bc4: &SpatialValueModel) -> (Vec<StateGroup>, usize, usize) {
    let mut paths = Vec::new();
    collect_placement_files(Path::new(dir), &mut paths);
    paths.sort();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut active_buf = [0u16; SPARSE_DIM];
    let mut dense_buf = [0.0f32; DENSE_DIM];
    let mut z_buf = [0.0f32; DENSE_DIM];
    let mut a1_buf = [0.0f32; SPATIAL_H1];
    let mut a2_buf = [0.0f32; SPATIAL_H2];

    let mut groups = Vec::new();
    let mut games_ok = 0usize;
    let mut skipped = 0usize;

    for (gid, path) in paths.iter().enumerate() {
        let raw = fs::read_to_string(path).expect("read placements");
        let pls: Vec<Placement> = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let n_pcs = pls.len();
        if n_pcs < 120 || n_pcs > 210 {
            continue;
        }
        let weight = ((182.0 - n_pcs as f32).max(1.0) / 7.0).clamp(0.5, 3.0);
        let mut bt = BagTracker::new();

        for (step_idx, pl) in pls.iter().enumerate() {
            let obs = &pl.observable_at_turn_start;
            let root_board = ascii_to_fast_board(&obs.board_ascii, pl.garbage_height_before_lock);
            let target_board = ascii_to_fast_board(&pl.board_after_clear_before_garbage_ascii, pl.garbage_height_after_clear);
            let hold_col = obs.hold_piece.as_deref().map(parse_color);
            let mut q_cols = Vec::with_capacity(6);
            q_cols.push(parse_color(&obs.active_piece));
            for p in &obs.visible_previews {
                q_cols.push(parse_color(p));
            }
            let bag_mask = bt.observe(hold_col, &q_cols);
            if pl.lines_remaining_before <= 7 && pl.lines_remaining_before == pl.garbage_height_before_lock {
                continue;
            }
            let hold0 = hold_col.map(|c| color_to_idx(c) as u8);
            let vis_q: Vec<u8> = q_cols.iter().map(|&c| color_to_idx(c) as u8).collect();
            let cur0 = vis_q.first().copied();
            let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };

            pgen.generate_for_state(&fst, &root_board, cur0, c_h0, &mut places);
            if places.len() < 2 {
                continue;
            }
            let mut chosen_idx: Option<usize> = None;
            let mut cands: Vec<CandFeat> = Vec::with_capacity(places.len());
            for (pi, &fp) in places.iter().enumerate() {
                let mut b2 = root_board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                let rem2 = pl.lines_remaining_before.saturating_sub(ds2 as u16);

                if chosen_idx.is_none()
                    && fp.did_hold == pl.hold_used
                    && l2 as usize == pl.lines_cleared
                    && ds2 as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&b2, &target_board)
                {
                    chosen_idx = Some(pi);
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
                let mc_rem_pcs = n_pcs.saturating_sub(step_idx + 1) as f32;
                groups.push(StateGroup { game_id: gid, weight, chosen_idx: ci, mc_rem_pcs, cands });
            } else {
                skipped += 1;
            }
        }
        games_ok += 1;
    }
    (groups, games_ok, skipped)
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
            if v < best_v { best_v = v; best_i = i; }
            let dv = (v - c.bc4_v) as f64;
            v_drift_sq += dv * dv;
            v_cnt += 1;
            logits.push(-v / tau);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f32 = logits.iter().map(|&l| (l - max_l).exp()).sum();
        let log_p = logits[g.chosen_idx] - max_l - sum_e.ln();
        ce_sum += (-log_p) as f64;
        if best_i == g.chosen_idx { top1_ok += 1; }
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
    let jstris_dir = args.get(1).expect("usage: train_jstris_elite <jstris_placements_dir> <out_model> [base_model] [epochs] [lr] [val_pres] [tau]");
    let out_model = args.get(2).cloned().unwrap_or_else(|| "models/spatial_polaris_elite.txt".to_string());
    let base_model = args.get(3).cloned().unwrap_or_else(|| "models/spatial_bc4.txt".to_string());
    let epochs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
    let lr: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1.5e-4);
    let val_pres: f32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.50);
    let tau: f32 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(0.30);
    let mc_weight: f32 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let anchor = 1e-3f32;

    let mut init_mdl = SpatialValueModel::load_from_file(&base_model).expect("load base model");
    init_mdl.prepare_fast();
    let mut mdl = init_mdl.clone();

    let t0 = Instant::now();
    println!("=== train_jstris_elite: Superhuman Jstris Legal p=5 Distillation ===");
    println!("Base: {base_model} | Dir: {jstris_dir} -> Out: {out_model}");
    let (groups, games_ok, skipped) = load_jstris_dataset(jstris_dir, &init_mdl);
    println!(
        "Loaded {} states from {} Jstris games (skipped_match={}, wall={:.1}s)",
        groups.len(), games_ok, skipped, t0.elapsed().as_secs_f64()
    );
    assert!(!groups.is_empty(), "no Jstris placements.json found in {jstris_dir}");

    let mut train_idx: Vec<usize> = Vec::new();
    let mut val_idx: Vec<usize> = Vec::new();
    let val_mod = if games_ok >= 10 { 10 } else { games_ok.max(2) };
    for (i, g) in groups.iter().enumerate() {
        if games_ok >= 2 && g.game_id % val_mod == 0 {
            val_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    if val_idx.is_empty() {
        println!("[WARN] games_ok < 2: skipping holdout val_ce (strict zero-overlap enforced)");
    }
    let val_refs: Vec<&StateGroup> = val_idx.iter().map(|&i| &groups[i]).collect();
    println!("Split: train={} states | val={} states | epochs={} lr={} val_pres={} tau={} mc_w={}",
        train_idx.len(), val_refs.len(), epochs, lr, val_pres, tau, mc_weight);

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
    let mut rng = 0x162_167_BEEFu64;
    let bs = 64usize;

    for ep in 1..=epochs {
        let te = Instant::now();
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
                    vs.push(v); raw_mlps.push(rm); zs.push(z); a1s.push(a1); a2s.push(a2);
                }
                let mut exps = Vec::with_capacity(k_len);
                let mut sum_e = 0.0f32;
                for &v in &vs {
                    let e = (-v / tau - max_l).exp();
                    exps.push(e);
                    sum_e += e;
                }
                tr_ce_sum += (-(exps[g.chosen_idx] / sum_e).max(1e-12).ln()) as f64;
                let w_s = g.weight * inv_b;
                let gauge_only = mc_weight < 0.0;
                let mean_diff = if gauge_only {
                    let s: f32 = (0..k_len).map(|i| vs[i] - g.cands[i].bc4_v).sum();
                    s / (k_len as f32)
                } else {
                    0.0
                };
                for i in 0..k_len {
                    let p_i = exps[i] / sum_e;
                    let target_i = if i == g.chosen_idx { 1.0 } else { 0.0 };
                    let d_ce = (target_i - p_i) / tau;
                    let d_pres = if gauge_only {
                        2.0 * val_pres * mean_diff / (k_len as f32)
                    } else {
                        2.0 * val_pres * (vs[i] - g.cands[i].bc4_v) / (k_len as f32)
                    };
                    let d_mc = if mc_weight > 0.0 && i == g.chosen_idx {
                        let err = vs[i] - g.mc_rem_pcs;
                        let huber_g = err.clamp(-5.0, 5.0);
                        mc_weight * huber_g
                    } else {
                        0.0
                    };
                    let d_out = w_s * (d_ce + d_pres + d_mc);
                    backward_cand(&mdl, &g.cands[i], &zs[i], &a1s[i], &a2s[i], raw_mlps[i], d_out, &mut gbuf);
                }
                if gauge_only {
                    // Freeze lin_dense[0] (rem_garbage) slope so multi-ply step_cost=1.00 stays calibrated
                    gbuf.lin_dense[0] = 0.0;
                }
            }
            adam_t += 1;
            let eff_anchor = if mc_weight < 0.0 { 1e-4 } else { anchor };
            apply_adam(&mut mdl, &init_mdl, &gbuf, &mut mbuf, &mut vbuf, lr, eff_anchor, adam_t);
        }

        let (ce, t1, dr) = eval_val_set(&mdl, &val_refs, tau);
        let tv = Instant::now();
        let (dm, dmn, dp10, dtop, dnds) = eval_live_dev20(&mdl, 400);
        println!(
            "Ep {ep}/{epochs} | tr_ce={:.4} val_ce={ce:.4} top1={t1:.2}% v_drift={dr:.3} ({:.1}s) | dev20@s400: mean={dm:.2} min={dmn} P10={dp10} top={dtop} nds={dnds:.2} ({:.1}s)",
            tr_ce_sum / train_idx.len() as f64, te.elapsed().as_secs_f64(), tv.elapsed().as_secs_f64()
        );
        if dtop == 0 && dm < best_dev_mean {
            best_dev_mean = dm;
            let mut save_m = mdl.clone();
            save_m.prepare_fast();
            save_m.save_to_file(&out_model).expect("save jstris elite model");
            println!("  >>> NEW BEST saved to {out_model} (dev20@s400 mean={best_dev_mean:.2}, min={dmn})!");
        }
    }
}
