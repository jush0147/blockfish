use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlaceGen, FastShapeTable},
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
    if let Some(h) = hold { m |= 1u8 << h; }
    for &p in vis_q.iter().take(3) { m |= 1u8 << p; }
    if vis_q.len() < 3 { m |= bag_mask; }
    m
}

fn collect_placement_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_placement_files(&p, out);
            } else if p.file_name().and_then(|s| s.to_str()).map_or(false, |n| n.ends_with(".placements.json")) {
                out.push(p);
            }
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5b8bc3a0-1602-4bc4-854f-7876246961f1/scratch/jrr/polaris_197";
    let mut paths = Vec::new();
    collect_placement_files(Path::new(dir), &mut paths);
    paths.sort();

    let mut bc4 = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    bc4.prepare_fast();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);

    let mut total = 0usize;
    let mut lin_top = [0usize; 5]; // top 1, 3, 10, 16, 24
    let mut mlp_top = [0usize; 5];
    let mut lin_missed_mlp_top10 = 0usize;
    let mut lin_missed_mlp_top3 = 0usize;
    let mut n_mixed = 0usize;
    let mut lin_top10_mixed = 0usize;
    let mut mlp_top10_mixed = 0usize;
    let mut n_ds = 0usize;
    let mut lin_top10_ds = 0usize;
    let mut mlp_top10_ds = 0usize;
    let mut n_0ds = 0usize;
    let mut lin_top10_0ds = 0usize;
    let mut mlp_top10_0ds = 0usize;
    let mut cands_sum = 0usize;

    for path in &paths {
        let raw = fs::read_to_string(path).expect("read");
        let pls: Vec<Placement> = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if pls.len() < 120 || pls.len() > 210 { continue; }
        let mut bt = BagTracker::new();
        for pl in &pls {
            let obs = &pl.observable_at_turn_start;
            let root_board = ascii_to_fast_board(&obs.board_ascii, pl.garbage_height_before_lock);
            let target_board = ascii_to_fast_board(&pl.board_after_clear_before_garbage_ascii, pl.garbage_height_after_clear);
            let hold_col = obs.hold_piece.as_deref().map(parse_color);
            let mut q_cols = Vec::with_capacity(6);
            q_cols.push(parse_color(&obs.active_piece));
            for p in &obs.visible_previews { q_cols.push(parse_color(p)); }
            let bag_mask = bt.observe(hold_col, &q_cols);
            if pl.lines_remaining_before <= 7 && pl.lines_remaining_before == pl.garbage_height_before_lock {
                continue;
            }
            let hold0 = hold_col.map(|c| color_to_idx(c) as u8);
            let vis_q: Vec<u8> = q_cols.iter().map(|&c| color_to_idx(c) as u8).collect();
            let cur0 = vis_q.first().copied();
            let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };

            pgen.generate_for_state(&fst, &root_board, cur0, c_h0, &mut places);
            if places.len() < 2 { continue; }
            let mut ci: Option<usize> = None;
            let mut lin_sc: Vec<(usize, i64)> = Vec::with_capacity(places.len());
            let mut mlp_sc: Vec<(usize, i64)> = Vec::with_capacity(places.len());

            for (pi, &fp) in places.iter().enumerate() {
                let mut b2 = root_board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                let rem2 = pl.lines_remaining_before.saturating_sub(ds2 as u16);
                if ci.is_none()
                    && fp.did_hold == pl.hold_used
                    && l2 as usize == pl.lines_cleared
                    && ds2 as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&b2, &target_board)
                {
                    ci = Some(pi);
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
                let vl = bc4.evaluate_linear_board_with_bag_no_pe(&b2, rem2, in_hand2, avail2);
                let vm = bc4.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2);
                lin_sc.push((pi, vl));
                mlp_sc.push((pi, vm));
            }
            let Some(chosen) = ci else { continue; };
            total += 1;
            cands_sum += places.len();

            lin_sc.sort_unstable_by_key(|x| x.1);
            mlp_sc.sort_unstable_by_key(|x| x.1);
            let rl = lin_sc.iter().position(|x| x.0 == chosen).unwrap();
            let rm = mlp_sc.iter().position(|x| x.0 == chosen).unwrap();

            for (bi, &k) in [1usize, 3, 10, 16, 24].iter().enumerate() {
                if rl < k { lin_top[bi] += 1; }
                if rm < k { mlp_top[bi] += 1; }
            }
            if rl >= 10 && rm < 10 { lin_missed_mlp_top10 += 1; }
            if rl >= 10 && rm < 3 { lin_missed_mlp_top3 += 1; }

            if pl.garbage_lines_cleared_on_turn > 0 && pl.lines_cleared > pl.garbage_lines_cleared_on_turn {
                n_mixed += 1;
                if rl < 10 { lin_top10_mixed += 1; }
                if rm < 10 { mlp_top10_mixed += 1; }
            }
            if pl.garbage_lines_cleared_on_turn > 0 {
                n_ds += 1;
                if rl < 10 { lin_top10_ds += 1; }
                if rm < 10 { mlp_top10_ds += 1; }
            } else {
                n_0ds += 1;
                if rl < 10 { lin_top10_0ds += 1; }
                if rm < 10 { mlp_top10_0ds += 1; }
            }
        }
    }

    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!("=== 195-Game Polaris Pruning & Recall X-Ray (n={} moves, avg_cands={:.1}, {:.1}s) ===", total, cands_sum as f64 / total as f64, t0.elapsed().as_secs_f64());
    println!("  BC-4 Linear-only (used by SO-ISMCTS expand_node): top1={:.2}%  top3={:.2}%  top10={:.2}%  top16={:.2}%  top24={:.2}%",
        pct(lin_top[0], total), pct(lin_top[1], total), pct(lin_top[2], total), pct(lin_top[3], total), pct(lin_top[4], total));
    println!("  BC-4 FULL-MLP    (used only at leaf!):            top1={:.2}%  top3={:.2}%  top10={:.2}%  top16={:.2}%  top24={:.2}%",
        pct(mlp_top[0], total), pct(mlp_top[1], total), pct(mlp_top[2], total), pct(mlp_top[3], total), pct(mlp_top[4], total));
    println!("  Linear pruned (>=10) but MLP kept (<10): {} ({:.2}%) | MLP top-3: {} ({:.2}%)",
        lin_missed_mlp_top10, pct(lin_missed_mlp_top10, total), lin_missed_mlp_top3, pct(lin_missed_mlp_top3, total));
    println!("  Top-10 Recall by move type:");
    println!("    DS>0 moves (n={:5}):   Linear={:.2}%  FULL-MLP={:.2}%", n_ds, pct(lin_top10_ds, n_ds), pct(mlp_top10_ds, n_ds));
    println!("    Mixed DS+NDS (n={:5}): Linear={:.2}%  FULL-MLP={:.2}%", n_mixed, pct(lin_top10_mixed, n_mixed), pct(mlp_top10_mixed, n_mixed));
    println!("    0-DS moves (n={:5}):   Linear={:.2}%  FULL-MLP={:.2}%", n_0ds, pct(lin_top10_0ds, n_0ds), pct(mlp_top10_0ds, n_0ds));
}
