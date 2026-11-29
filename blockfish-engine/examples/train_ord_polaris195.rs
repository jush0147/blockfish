use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlaceGen, FastShapeTable},
        ordered_val::{OrderedValueResidual, ORD_HIDDEN_DIM, ORD_INPUT_DIM},
        spatial_val::SpatialValueModel,
        BagTracker,
    },
    Color,
};
use serde::Deserialize;
use std::convert::TryFrom;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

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

struct OrdCand {
    bc4_cp: f32,
    feat: [f32; ORD_INPUT_DIM],
}

struct OrdGroup {
    game_id: usize,
    chosen_idx: usize,
    cands: Vec<OrdCand>,
}

fn collect_placement_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_placement_files(&p, out);
            } else if p
                .file_name()
                .and_then(|s| s.to_str())
                .map_or(false, |n| n == "placements.json" || n.ends_with(".placements.json"))
            {
                out.push(p);
            }
        }
    }
}

fn load_dataset(dir: &str, bc4: &SpatialValueModel, queue_blind: bool) -> (Vec<OrdGroup>, usize) {
    let mut paths = Vec::new();
    collect_placement_files(Path::new(dir), &mut paths);
    paths.sort();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut groups = Vec::with_capacity(33000);
    let mut games_ok = 0usize;

    for (gid, path) in paths.iter().enumerate() {
        let raw = fs::read_to_string(path).expect("read");
        let pls: Vec<Placement> = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if pls.len() < 120 || pls.len() > 210 {
            continue;
        }
        let mut bt = BagTracker::new();
        for pl in &pls {
            let obs = &pl.observable_at_turn_start;
            let root_board = ascii_to_fast_board(&obs.board_ascii, pl.garbage_height_before_lock);
            let target_board = ascii_to_fast_board(
                &pl.board_after_clear_before_garbage_ascii,
                pl.garbage_height_after_clear,
            );
            let hold_col = obs.hold_piece.as_deref().map(parse_color);
            let mut q_cols = Vec::with_capacity(6);
            q_cols.push(parse_color(&obs.active_piece));
            for p in &obs.visible_previews {
                q_cols.push(parse_color(p));
            }
            let bag_mask = bt.observe(hold_col, &q_cols);
            if pl.lines_remaining_before <= 7
                && pl.lines_remaining_before == pl.garbage_height_before_lock
            {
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
            let mut cands = Vec::with_capacity(places.len());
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
                let bc4_cp = bc4.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2) as f32;
                let mut feat = [0.0f32; ORD_INPUT_DIM];
                OrderedValueResidual::extract_features_ex(&b2, rem2, held2, rem_vis, queue_blind, &mut feat);
                cands.push(OrdCand { bc4_cp, feat });
            }
            if let Some(ci) = chosen_idx {
                groups.push(OrdGroup { game_id: gid, chosen_idx: ci, cands });
            }
        }
        games_ok += 1;
    }
    (groups, games_ok)
}

#[inline]
fn forward_ord(m: &OrderedValueResidual, feat: &[f32; ORD_INPUT_DIM], h_out: &mut [f32; ORD_HIDDEN_DIM]) -> f32 {
    let mut out = m.b2;
    for h in 0..ORD_HIDDEN_DIM {
        let row = &m.w1[(h * ORD_INPUT_DIM)..((h + 1) * ORD_INPUT_DIM)];
        let mut s = m.b1[h];
        for i in 0..ORD_INPUT_DIM {
            s += row[i] * feat[i];
        }
        let a = if s > 0.0 { s } else { 0.0 };
        h_out[h] = a;
        out += a * m.w2[h];
    }
    out.clamp(-m.max_abs_cp, m.max_abs_cp)
}

fn eval_val(m: &OrderedValueResidual, val: &[&OrdGroup], tau_cp: f32) -> (f64, f64, f64, f64) {
    let mut h_buf = [0.0f32; ORD_HIDDEN_DIM];
    let mut ce_sum = 0.0f64;
    let mut top1 = 0usize;
    let mut top3 = 0usize;
    let mut res_sq = 0.0f64;
    let mut cnt = 0usize;
    for g in val {
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(g.cands.len());
        let mut max_l = f32::NEG_INFINITY;
        for (i, c) in g.cands.iter().enumerate() {
            let rv = forward_ord(m, &c.feat, &mut h_buf);
            res_sq += (rv as f64) * (rv as f64);
            cnt += 1;
            let tot = c.bc4_cp + rv;
            let l = -tot / tau_cp;
            if l > max_l { max_l = l; }
            scores.push((i, tot));
        }
        let sum_e: f32 = scores.iter().map(|&(_, v)| (-v / tau_cp - max_l).exp()).sum();
        let chosen_v = scores[g.chosen_idx].1;
        ce_sum += (-(-chosen_v / tau_cp - max_l - sum_e.ln())) as f64;
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        let rank = scores.iter().position(|x| x.0 == g.chosen_idx).unwrap();
        if rank == 0 { top1 += 1; }
        if rank < 3 { top3 += 1; }
    }
    let n = val.len().max(1) as f64;
    (ce_sum / n, 100.0 * top1 as f64 / n, 100.0 * top3 as f64 / n, (res_sq / cnt.max(1) as f64).sqrt())
}

fn train_one(tag: &str, dir: &str, bc4: &SpatialValueModel, queue_blind: bool, out_path: &str) {
    let t0 = Instant::now();
    let (groups, games_ok) = load_dataset(dir, bc4, queue_blind);
    let mut train_idx = Vec::new();
    let mut val_idx = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        if g.game_id % 10 == 0 { val_idx.push(i); } else { train_idx.push(i); }
    }
    let val_refs: Vec<&OrdGroup> = val_idx.iter().map(|&i| &groups[i]).collect();

    let mut mdl = OrderedValueResidual::new_zero_head(42);
    mdl.queue_blind = queue_blind;
    let tau_cp = 30.0f32;
    let lr = 1.5e-3f32;
    let wd = 1e-4f32;
    let epochs = 8usize;
    let bs = 64usize;

    let (ce0, t10, t30, _) = eval_val(&mdl, &val_refs, tau_cp);
    println!(
        "\n=== {} (queue_blind={}, games={}, train={}, val={}, load={:.1}s) ===",
        tag, queue_blind, games_ok, train_idx.len(), val_refs.len(), t0.elapsed().as_secs_f64()
    );
    println!("  Ep 0 BASE | val_ce={:.4} top1={:.2}% top3={:.2}%", ce0, t10, t30);

    let n_w1 = ORD_HIDDEN_DIM * ORD_INPUT_DIM;
    let mut gw1 = vec![0.0f32; n_w1];
    let mut gb1 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut gw2 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut gb2: f32;
    let mut mw1 = vec![0.0f32; n_w1];
    let mut vw1 = vec![0.0f32; n_w1];
    let mut mb1 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut vb1 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut mw2 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut vw2 = vec![0.0f32; ORD_HIDDEN_DIM];
    let mut mb2 = 0.0f32;
    let mut vb2 = 0.0f32;
    let mut adam_t = 0usize;
    let mut rng = 0x195_BEEFu64;
    let mut best_ce = ce0;

    for ep in 1..=epochs {
        let te = Instant::now();
        for i in (1..train_idx.len()).rev() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (rng as usize) % (i + 1);
            train_idx.swap(i, j);
        }
        for chunk in train_idx.chunks(bs) {
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            gb2 = 0.0;
            let inv_b = 1.0 / chunk.len() as f32;
            for &idx in chunk {
                let g = &groups[idx];
                let k = g.cands.len();
                let mut tots = Vec::with_capacity(k);
                let mut hs = Vec::with_capacity(k);
                let mut max_l = f32::NEG_INFINITY;
                for c in &g.cands {
                    let mut hb = [0.0f32; ORD_HIDDEN_DIM];
                    let rv = forward_ord(&mdl, &c.feat, &mut hb);
                    let tot = c.bc4_cp + rv;
                    let l = -tot / tau_cp;
                    if l > max_l { max_l = l; }
                    tots.push(tot);
                    hs.push(hb);
                }
                let mut exps = Vec::with_capacity(k);
                let mut sum_e = 0.0f32;
                for &t in &tots {
                    let e = (-t / tau_cp - max_l).exp();
                    exps.push(e);
                    sum_e += e;
                }
                for i in 0..k {
                    let p_i = exps[i] / sum_e;
                    let tgt = if i == g.chosen_idx { 1.0 } else { 0.0 };
                    let d_out = inv_b * (tgt - p_i) / tau_cp;
                    gb2 += d_out;
                    let hb = &hs[i];
                    let feat = &g.cands[i].feat;
                    for h in 0..ORD_HIDDEN_DIM {
                        if hb[h] > 0.0 {
                            gw2[h] += d_out * hb[h];
                            let dh = d_out * mdl.w2[h];
                            gb1[h] += dh;
                            let grow = &mut gw1[(h * ORD_INPUT_DIM)..((h + 1) * ORD_INPUT_DIM)];
                            for f in 0..ORD_INPUT_DIM {
                                if feat[f] != 0.0 {
                                    grow[f] += dh * feat[f];
                                }
                            }
                        }
                    }
                }
            }
            adam_t += 1;
            let bc1 = 1.0 - 0.9f32.powi(adam_t as i32);
            let bc2 = 1.0 - 0.999f32.powi(adam_t as i32);
            let step = |w: &mut f32, g: f32, m: &mut f32, v: &mut f32| {
                let gg = g + wd * (*w);
                *m = 0.9 * (*m) + 0.1 * gg;
                *v = 0.999 * (*v) + 0.001 * gg * gg;
                *w -= lr * (*m / bc1) / ((*v / bc2).sqrt() + 1e-8);
            };
            for i in 0..n_w1 { step(&mut mdl.w1[i], gw1[i], &mut mw1[i], &mut vw1[i]); }
            for h in 0..ORD_HIDDEN_DIM {
                step(&mut mdl.b1[h], gb1[h], &mut mb1[h], &mut vb1[h]);
                step(&mut mdl.w2[h], gw2[h], &mut mw2[h], &mut vw2[h]);
            }
            step(&mut mdl.b2, gb2, &mut mb2, &mut vb2);
        }
        let (ce, t1, t3, rrms) = eval_val(&mdl, &val_refs, tau_cp);
        println!(
            "  Ep {ep}/{epochs} | val_ce={ce:.4} top1={t1:.2}% top3={t3:.2}% res_rms={rrms:.1}cp ({:.1}s)",
            te.elapsed().as_secs_f64()
        );
        if ce < best_ce {
            best_ce = ce;
            mdl.save_to_file(out_path).expect("save ord");
        }
    }
}

fn main() {
    let dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5b8bc3a0-1602-4bc4-854f-7876246961f1/scratch/jrr/polaris_197";
    let mut bc4 = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    bc4.prepare_fast();
    train_one("PLACEBO_QueueBlind", dir, &bc4, true, "models/ord_polaris195_qb.txt");
    train_one("ORDERED_Next5", dir, &bc4, false, "models/ord_polaris195_ord.txt");
}
