use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastPlaceGen, FastShapeTable},
        spatial_val::SpatialValueModel,
        BagTracker,
    },
    Color,
};
use serde::{Deserialize, Serialize};
use std::convert::TryFrom;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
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

#[derive(Serialize, Deserialize)]
struct CompactGame {
    id: u32,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
    /// Per turn: [did_hold (0/1), color_idx, rot, norm_i, norm_j, spawn_after]
    /// If unmatched by FastPlaceGen, rot == 255.
    moves: Vec<[u8; 6]>,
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

fn collect_placement_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_placement_files(&p, out);
            } else if p
                .file_name()
                .and_then(|s| s.to_str())
                .map_or(false, |n| n.ends_with(".placements.json"))
            {
                out.push(p);
            }
        }
    }
}

fn cmd_pack(dir: &str, out_json: &str) {
    let t0 = Instant::now();
    let mut paths = Vec::new();
    collect_placement_files(Path::new(dir), &mut paths);
    paths.sort();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut games: Vec<CompactGame> = Vec::new();
    let mut skipped_games = 0usize;

    for (gid, path) in paths.iter().enumerate() {
        let raw = fs::read_to_string(path).expect("read");
        let pls: Vec<Placement> = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if pls.len() < 120 || pls.len() > 210 {
            continue;
        }
        let g0 = pls[0].garbage_height_before_lock as usize;
        let b0 = &pls[0].observable_at_turn_start.board_ascii;
        let mut init_holes = Vec::with_capacity(g0);
        for r in 0..g0 {
            init_holes.push(b0[19 - r].find('.').expect("init hole") as u8);
        }
        let mut spawn_holes = Vec::with_capacity(100);
        let mut spawn_after = vec![0u8; pls.len()];
        for i in 1..pls.len() {
            let pa = pls[i - 1].garbage_height_after_clear as usize;
            let cb = pls[i].garbage_height_before_lock as usize;
            if cb > pa {
                let n_new = cb - pa;
                spawn_after[i - 1] = n_new as u8;
                let bi = &pls[i].observable_at_turn_start.board_ascii;
                for k in 0..n_new {
                    let r = n_new - 1 - k;
                    spawn_holes.push(bi[19 - r].find('.').expect("spawn hole") as u8);
                }
            }
        }
        if init_holes.len() + spawn_holes.len() != 100 {
            skipped_games += 1;
            continue;
        }
        let mut pieces = String::with_capacity(pls.len() + 8);
        pieces.push_str(&pls[0].observable_at_turn_start.active_piece);
        for p in &pls[0].observable_at_turn_start.visible_previews {
            pieces.push_str(p);
        }
        for i in 1..pls.len() {
            let ph = pls[i - 1].observable_at_turn_start.hold_piece.is_some();
            let uh = pls[i - 1].hold_used;
            let vis = &pls[i].observable_at_turn_start.visible_previews;
            if !ph && uh {
                let n = vis.len();
                pieces.push_str(&vis[n - 2]);
                pieces.push_str(&vis[n - 1]);
            } else {
                pieces.push_str(vis.last().unwrap());
            }
        }

        let mut moves: Vec<[u8; 6]> = Vec::with_capacity(pls.len());
        let mut all_ok = true;
        for (i, pl) in pls.iter().enumerate() {
            let obs = &pl.observable_at_turn_start;
            let root_board = ascii_to_fast_board(&obs.board_ascii, pl.garbage_height_before_lock);
            let target_board = ascii_to_fast_board(
                &pl.board_after_clear_before_garbage_ascii,
                pl.garbage_height_after_clear,
            );
            let hold0 = obs.hold_piece.as_deref().map(|s| color_to_idx(parse_color(s)) as u8);
            let cur0 = Some(color_to_idx(parse_color(&obs.active_piece)) as u8);
            let next0 = obs.visible_previews.first().map(|s| color_to_idx(parse_color(s)) as u8);
            let c_h0 = if hold0.is_some() { hold0 } else { next0 };

            pgen.generate_for_state(&fst, &root_board, cur0, c_h0, &mut places);
            let mut found: Option<[u8; 6]> = None;
            for &fp in &places {
                let mut b2 = root_board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                if fp.did_hold == pl.hold_used
                    && l2 as usize == pl.lines_cleared
                    && ds2 as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&b2, &target_board)
                {
                    found = Some([
                        fp.did_hold as u8,
                        fp.color_idx,
                        fp.tf.2 as u8,
                        fp.norm_i as u8,
                        fp.norm_j as u8,
                        spawn_after[i],
                    ]);
                    break;
                }
            }
            if let Some(m) = found {
                moves.push(m);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            games.push(CompactGame {
                id: gid as u32,
                init_holes,
                spawn_holes,
                pieces,
                moves,
            });
        } else {
            skipped_games += 1;
        }
    }

    let s = serde_json::to_string(&games).expect("serialize");
    fs::write(out_json, &s).expect("write compact json");
    println!(
        "Packed {} exact-replayable games (skipped={}) -> {} ({:.1} KB) in {:.1}s",
        games.len(),
        skipped_games,
        out_json,
        s.len() as f64 / 1024.0,
        t0.elapsed().as_secs_f64()
    );
}

#[inline]
fn pack_move_rec(
    out: &mut Vec<u8>,
    b: &FastBoard,
    rem_g: u16,
    held: Option<u8>,
    next5: [u8; 5],
    bag_mask: u8,
    lines: u8,
    ds_d: u8,
) {
    let mut rec = [0u8; 44];
    for r in 0..16 {
        let le = (b.data[r] & 0x3FF).to_le_bytes();
        rec[2 * r] = le[0];
        rec[2 * r + 1] = le[1];
    }
    rec[32] = b.rows;
    rec[33] = b.garbage_rows;
    rec[34] = rem_g.min(255) as u8;
    rec[35] = held.unwrap_or(7);
    for k in 0..5 {
        rec[36 + k] = next5[k];
    }
    rec[41] = bag_mask;
    rec[42] = lines;
    rec[43] = ds_d;
    out.extend_from_slice(&rec);
}

fn spawn_garbage_rows(b: &mut FastBoard, num: usize, holes: &[u8], cursor: &mut usize) {
    if num == 0 { return; }
    let cur_rows = b.rows as usize;
    for r in (0..cur_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let h = holes[*cursor];
        *cursor += 1;
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = (cur_rows + num) as u8;
    b.garbage_rows = b.garbage_rows.saturating_add(num as u8);
}

#[inline]
fn avail_mask_from_vis(hold: Option<u8>, vis_q: &[u8], bag_mask: u8) -> u8 {
    let mut m = 0u8;
    if let Some(h) = hold { m |= 1u8 << h; }
    for &p in vis_q.iter().take(3) { m |= 1u8 << p; }
    if vis_q.len() < 3 { m |= bag_mask; }
    m
}

fn cmd_bfds(compact_json: &str, out_bin: &str, bc4_opt: Option<&SpatialValueModel>) {
    let t0 = Instant::now();
    let raw = fs::read_to_string(compact_json).expect("read compact json");
    let games: Vec<CompactGame> = serde_json::from_str(&raw).expect("parse compact json");

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);

    let mut body: Vec<u8> = Vec::with_capacity(64 * 1024 * 1024);
    let mut n_decs = 0u32;
    let mut n_val = 0u32;

    for (gi, g) in games.iter().enumerate() {
        let is_val = (gi % 10) == 0;
        let q: Vec<u8> = g
            .pieces
            .chars()
            .map(|c| color_to_idx(Color::try_from(c).unwrap()) as u8)
            .collect();
        let mut b = FastBoard::empty();
        for (r, &h) in g.init_holes.iter().enumerate() {
            b.data[r] = 0xFFFFu16 & !(1u16 << h);
        }
        b.rows = g.init_holes.len() as u8;
        b.garbage_rows = g.init_holes.len() as u8;

        let mut rem_g = 100u16;
        let mut hold: Option<u8> = None;
        let mut q_pos = 0usize;
        let mut hole_cur = 0usize;
        let mut bt = BagTracker::new();
        let n_pcs = g.moves.len();

        for (step, &mv) in g.moves.iter().enumerate() {
            let h_c = hold.map(|i| idx_to_color(i as usize));
            let vis_end = (q_pos + 6).min(q.len());
            let vis_q = &q[q_pos..vis_end];
            let vis_c: Vec<Color> = vis_q.iter().map(|&i| idx_to_color(i as usize)).collect();
            let bag_mask = bt.observe(h_c, &vis_c);

            let cur0 = vis_q.first().copied();
            let c_h0 = if hold.is_some() { hold } else { vis_q.get(1).copied() };

            let skip_endgame = rem_g <= 7 && rem_g == b.garbage_rows as u16;
            pgen.generate_for_state(&fst, &b, cur0, c_h0, &mut places);

            let mut target_idx: Option<usize> = None;
            let mut chosen_res: Option<(FastBoard, u8, u8)> = None;

            for (pi, &fp) in places.iter().enumerate() {
                if fp.did_hold as u8 == mv[0]
                    && fp.color_idx == mv[1]
                    && fp.tf.2 as u8 == mv[2]
                    && fp.norm_i as u8 == mv[3]
                    && fp.norm_j as u8 == mv[4]
                {
                    target_idx = Some(pi);
                    let mut b2 = b;
                    let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                    chosen_res = Some((b2, l2, ds2));
                    break;
                }
            }

            if !skip_endgame && places.len() >= 2 && places.len() <= 255 {
                if let Some(ti) = target_idx {
                    let rem_pcs = n_pcs.saturating_sub(step) as u16;
                    let nm = places.len() as u8;
                    let flags = if is_val { 1u8 } else { 0u8 };
                    body.extend_from_slice(&g.id.to_le_bytes());
                    body.extend_from_slice(&(step as u16).to_le_bytes());
                    body.extend_from_slice(&rem_pcs.to_le_bytes());
                    body.push(nm);
                    body.push(ti as u8);
                    body.push(flags);
                    body.push(0u8);

                    for &fp in &places {
                        let mut b2 = b;
                        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                        let rem2 = rem_g.saturating_sub(ds2 as u16);
                        let (held2, q_start) = if hold.is_some() {
                            if fp.did_hold { (cur0, 1usize) } else { (hold, 1usize) }
                        } else if fp.did_hold {
                            (cur0, 2usize)
                        } else {
                            (None, 1usize)
                        };
                        let mut next5 = [7u8; 5];
                        for k in 0..5 {
                            if q_start + k < vis_q.len() {
                                next5[k] = vis_q[q_start + k];
                            }
                        }
                        pack_move_rec(&mut body, &b2, rem2, held2, next5, bag_mask, l2, ds2);
                        if let Some(bc4) = bc4_opt {
                            let rem_vis = if q_start < vis_q.len() { &vis_q[q_start..] } else { &[] };
                            let in_hand2 = held2.or_else(|| rem_vis.first().copied());
                            let avail2 = avail_mask_from_vis(held2, rem_vis, bag_mask);
                            let base_v = bc4.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2) as f32 * 0.01;
                            body.extend_from_slice(&base_v.to_le_bytes());
                        }
                    }
                    n_decs += 1;
                    if is_val { n_val += 1; }
                }
            }

            // Advance real state
            let (mut b_next, _l, ds) = chosen_res.expect("replay move must match");
            rem_g = rem_g.saturating_sub(ds as u16);
            if hold.is_some() {
                if mv[0] != 0 { hold = cur0; q_pos += 1; } else { q_pos += 1; }
            } else if mv[0] != 0 {
                hold = cur0; q_pos += 2;
            } else {
                q_pos += 1;
            }
            spawn_garbage_rows(&mut b_next, mv[5] as usize, &g.spawn_holes, &mut hole_cur);
            b = b_next;
        }
    }

    let magic = if bc4_opt.is_some() { b"BFDS0002" } else { b"BFDS0001" };
    let f = File::create(out_bin).expect("create bfds");
    let mut w = BufWriter::new(f);
    w.write_all(magic).unwrap();
    w.write_all(&(games.len() as u32).to_le_bytes()).unwrap();
    w.write_all(&n_decs.to_le_bytes()).unwrap();
    w.write_all(&body).unwrap();
    w.flush().unwrap();
    println!(
        "Exported {}: {} games, {} decisions (train={}, val={}) -> {} ({:.1} MB) in {:.1}s",
        std::str::from_utf8(magic).unwrap(),
        games.len(),
        n_decs,
        n_decs - n_val,
        n_val,
        out_bin,
        (16 + body.len()) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("pack") => cmd_pack(&args[2], &args[3]),
        Some("bfds") => cmd_bfds(&args[2], &args[3], None),
        Some("bfds2") => {
            let model_path = args.get(4).map(|s| s.as_str()).unwrap_or("models/spatial_bc4.txt");
            let mut bc4 = SpatialValueModel::load_from_file(model_path).expect("load bc4");
            bc4.prepare_fast();
            cmd_bfds(&args[2], &args[3], Some(&bc4));
        }
        _ => eprintln!("usage: export_polaris_bfds <pack|bfds|bfds2> <in> <out> [bc4_model]"),
    }
}
