use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastPlaceGen, FastShapeTable},
        spatial_val::SpatialValueModel,
        BagTracker,
    },
    Color, Input, StackerExt as _,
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
    /// If unmatched by FastPlaceGen, rot == 255 and norm_i == ds_cleared.
    moves: Vec<[u8; 6]>,
    /// Rare fallback pre-spawn boards for turns with rot == 255: (step, rows, g_rows, row_bits)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    overrides: Vec<(u16, u8, u8, Vec<u16>)>,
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

fn cmd_pack(dir: &str, out_json: &str, mode: u8) {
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
        let mut overrides: Vec<(u16, u8, u8, Vec<u16>)> = Vec::new();
        let mut had_unmatched = false;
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
                had_unmatched = true;
                if mode == 0 {
                    break;
                }
                moves.push([
                    pl.hold_used as u8,
                    0,
                    255,
                    pl.garbage_lines_cleared_on_turn as u8,
                    0,
                    spawn_after[i],
                ]);
                let rows_vec: Vec<u16> = target_board.data[..target_board.rows as usize]
                    .iter()
                    .map(|&v| v & 0x3FF)
                    .collect();
                overrides.push((i as u16, target_board.rows, target_board.garbage_rows, rows_vec));
            }
        }
        let keep = match mode {
            0 => !had_unmatched,
            1 => had_unmatched,
            _ => true,
        };
        if keep {
            games.push(CompactGame {
                id: gid as u32,
                init_holes,
                spawn_holes,
                pieces,
                moves,
                overrides,
            });
        } else {
            skipped_games += 1;
        }
    }

    let s = serde_json::to_string(&games).expect("serialize");
    fs::write(out_json, &s).expect("write compact json");
    println!(
        "Packed {} games (mode={}, skipped={}) -> {} ({:.1} KB) in {:.1}s",
        games.len(),
        mode,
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

#[derive(Deserialize)]
struct M5005Replay {
    record: M5005Record,
    moves: Vec<M5005Move>,
}

#[derive(Deserialize)]
struct M5005Record {
    seed: u64,
    completed_100l: bool,
}

#[derive(Deserialize)]
struct M5005Move {
    inputs: Vec<String>,
}

fn parse_input_str(s: &str) -> Input {
    match s {
        "Left" => Input::Left,
        "Right" => Input::Right,
        "CW" => Input::CW,
        "CCW" => Input::CCW,
        "Hold" => Input::Hold,
        "SD" => Input::SD,
        "HD" => Input::HD,
        other => panic!("unknown input: {}", other),
    }
}

fn stacker_to_fastboard(st: &Stacker) -> FastBoard {
    let mut b = FastBoard::empty();
    let mut max_r = 0u8;
    let mut max_g = 0u8;
    for ((r, c), cc) in st.matrix() {
        let ru = r as usize;
        let cu = c as usize;
        if ru < 32 && cu < 10 {
            b.data[ru] |= 1u16 << cu;
            if (ru + 1) as u8 > max_r {
                max_r = (ru + 1) as u8;
            }
            if cc == 'G' && (ru + 1) as u8 > max_g {
                max_g = (ru + 1) as u8;
            }
        }
    }
    for r in 0..max_r as usize {
        b.data[r] |= 0xFC00;
    }
    b.rows = max_r;
    b.garbage_rows = max_g;
    b
}

fn hole_of_row_u16(row: u16) -> u8 {
    let m = (!row) & 0x3FF;
    if m != 0 {
        m.trailing_zeros() as u8
    } else {
        0
    }
}

fn cmd_pack_m5005(dir: &str, out_json: &str) {
    let t0 = Instant::now();
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read m5005 dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);

    let mut games: Vec<CompactGame> = Vec::new();
    let mut skipped = 0usize;

    for p in &files {
        let raw = fs::read_to_string(p).expect("read m5005 replay");
        let rep: M5005Replay = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        if !rep.record.completed_100l || rep.moves.is_empty() {
            skipped += 1;
            continue;
        }

        let mut game_cfg = BSConfig::default();
        game_cfg.garbage.total_lines = Some(100);
        game_cfg.prng_seed = Some(rep.record.seed);
        let mut st = Stacker::new(Ruleset::guideline().into(), game_cfg);

        let b0 = stacker_to_fastboard(&st);
        let mut init_holes: Vec<u8> = Vec::with_capacity(b0.garbage_rows as usize);
        for r in 0..b0.garbage_rows as usize {
            init_holes.push(hole_of_row_u16(b0.data[r]));
        }

        let mut pieces = String::new();
        let mut q_recorded = 0usize;
        let mut hold: Option<u8> = None;
        let mut q_pos = 0usize;
        let mut spawn_holes: Vec<u8> = Vec::new();
        let mut moves: Vec<[u8; 6]> = Vec::with_capacity(rep.moves.len());
        let mut all_ok = true;

        for mv in &rep.moves {
            let snap = match st.snapshot() {
                Some(s) => s,
                None => {
                    all_ok = false;
                    break;
                }
            };
            while q_recorded < q_pos + snap.queue.len() {
                let idx = q_recorded - q_pos;
                pieces.push(snap.queue[idx].as_char());
                q_recorded += 1;
            }
            let b_before = stacker_to_fastboard(&st);
            let cur0 = Some(color_to_idx(snap.queue[0]) as u8);
            let c_h0 = if hold.is_some() {
                hold
            } else {
                snap.queue.get(1).map(|&c| color_to_idx(c) as u8)
            };

            let mut inputs: Vec<Input> = mv.inputs.iter().map(|s| parse_input_str(s)).collect();
            let hd = inputs.pop();
            if hd != Some(Input::HD) {
                all_ok = false;
                break;
            }
            let did_hold = inputs.first() == Some(&Input::Hold);
            st.run(inputs);
            let (lines, ds) = st.hard_drop();
            let b_after_spawn = stacker_to_fastboard(&st);

            let g_after_clear = b_before.garbage_rows.saturating_sub(ds as u8);
            let spawned = b_after_spawn.garbage_rows.saturating_sub(g_after_clear);
            for k in 0..spawned as usize {
                // spawn_garbage_rows puts oldest spawned at data[num-1-k]
                spawn_holes.push(hole_of_row_u16(b_after_spawn.data[spawned as usize - 1 - k]));
            }

            // Reconstruct pre-spawn target board by shifting down `spawned` rows
            let mut target_pre = FastBoard::empty();
            let sp = spawned as usize;
            let pre_rows = (b_after_spawn.rows as usize).saturating_sub(sp);
            for r in 0..pre_rows {
                target_pre.data[r] = b_after_spawn.data[r + sp];
            }
            target_pre.rows = pre_rows as u8;
            target_pre.garbage_rows = g_after_clear;

            pgen.generate_for_state(&fst, &b_before, cur0, c_h0, &mut places);
            let mut found: Option<[u8; 6]> = None;
            for &fp in &places {
                if fp.did_hold != did_hold {
                    continue;
                }
                let mut b2 = b_before;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                if l2 as usize == lines && ds2 as usize == ds && boards_equal(&b2, &target_pre) {
                    found = Some([
                        fp.did_hold as u8,
                        fp.color_idx,
                        fp.tf.2 as u8,
                        fp.norm_i as u8,
                        fp.norm_j as u8,
                        spawned,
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

            if hold.is_some() {
                if did_hold {
                    hold = cur0;
                    q_pos += 1;
                } else {
                    q_pos += 1;
                }
            } else if did_hold {
                hold = cur0;
                q_pos += 2;
            } else {
                q_pos += 1;
            }
        }

        if all_ok {
            games.push(CompactGame {
                id: rep.record.seed as u32,
                init_holes,
                spawn_holes,
                pieces,
                moves,
                overrides: Vec::new(),
            });
        } else {
            skipped += 1;
        }
    }

    let s = serde_json::to_string(&games).expect("serialize");
    fs::write(out_json, &s).expect("write m5005 compact json");
    println!(
        "Packed {} exact m5005 elite games (skipped={}) -> {} ({:.1} KB) in {:.1}s",
        games.len(),
        skipped,
        out_json,
        s.len() as f64 / 1024.0,
        t0.elapsed().as_secs_f64()
    );
}

fn spawn_crn_cheese(b: &mut FastBoard, rem_g: u16, lines_cleared: u8, crn_holes: &[u8; 10]) {
    let target_g: usize = if lines_cleared > 0 { 4 } else { 9 };
    let g = b.garbage_rows as usize;
    let unspawned = (rem_g as usize).saturating_sub(g);
    let num = target_g.saturating_sub(g).min(unspawned);
    if num == 0 {
        return;
    }
    let old_rows = b.rows as usize;
    if old_rows + num >= 32 {
        return;
    }
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let h = crn_holes[k.min(9)];
        b.data[num - 1 - k] = 0xFC00 | (0x3FF & !(1u16 << h));
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
}

fn compute_rem_g_after(g: &CompactGame, fst: &FastShapeTable) -> Vec<u16> {
    let mut b = FastBoard::empty();
    for (r, &h) in g.init_holes.iter().enumerate() {
        b.data[r] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = g.init_holes.len() as u8;
    b.garbage_rows = g.init_holes.len() as u8;
    let mut rem_g = 100u16;
    let mut hole_cur = 0usize;
    let mut out = Vec::with_capacity(g.moves.len());
    for (step, &mv) in g.moves.iter().enumerate() {
        let ds = if mv[2] == 255 {
            let ov = g
                .overrides
                .iter()
                .find(|(st, _, _, _)| *st as usize == step)
                .expect("override must exist for rot==255");
            let mut bn = FastBoard::empty();
            bn.rows = ov.1;
            bn.garbage_rows = ov.2;
            for (r, &bits) in ov.3.iter().enumerate() {
                bn.data[r] = 0xFC00 | (bits & 0x3FF);
            }
            b = bn;
            mv[3]
        } else {
            let o = &fst.shapes[mv[1] as usize].orients[mv[2] as usize];
            let (_l, ds, _) = b.place_and_sift(o, mv[3] as i8 as i16, mv[4] as i8 as i16);
            ds
        };
        rem_g = rem_g.saturating_sub(ds as u16);
        out.push(rem_g);
        spawn_garbage_rows(&mut b, mv[5] as usize, &g.spawn_holes, &mut hole_cur);
    }
    out
}

fn append_games_to_bfds(
    games: &[CompactGame],
    val_mod10: bool,
    repeat_train: usize,
    post_spawn: bool,
    bc4_opt: Option<&SpatialValueModel>,
    fst: &FastShapeTable,
    pgen: &mut FastPlaceGen,
    places: &mut Vec<blockfish::ai::fast::FastPlace>,
    body: &mut Vec<u8>,
    n_decs: &mut u32,
    n_val: &mut u32,
    local_k: usize,
) {
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    for (gi, g) in games.iter().enumerate() {
        let is_val = val_mod10 && ((gi % 10) == 0);
        let reps = if is_val { 1 } else { repeat_train };
        let rem_g_after = if local_k > 0 {
            compute_rem_g_after(g, fst)
        } else {
            Vec::new()
        };
        for _ in 0..reps {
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
                pgen.generate_for_state(fst, &b, cur0, c_h0, places);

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

                // Generate legal CRN non-adjacent random spawn holes for this decision (ZERO future peeking!)
                let mut crn_holes = [0u8; 10];
                if post_spawn {
                    let mut prev_h: u8 = if b.garbage_rows > 0 {
                        let m = (!b.data[0]) & 0x3FF;
                        if m != 0 { m.trailing_zeros() as u8 } else { 10 }
                    } else {
                        10
                    };
                    for k in 0..10 {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let h = if prev_h < 10 {
                            let mut x = ((rng >> 33) as u8) % 9;
                            if x >= prev_h { x += 1; }
                            x
                        } else {
                            ((rng >> 33) as u8) % 10
                        };
                        crn_holes[k] = h;
                        prev_h = h;
                    }
                }

                if !skip_endgame && places.len() >= 2 && places.len() <= 255 {
                    if let Some(ti) = target_idx {
                        let rem_pcs: u16 = if local_k > 0 {
                            // Exact afterstate target for s'_{step}: pieces strictly after `step`
                            // until `local_k` additional garbage lines are cleared (or game end),
                            // plus 1.65 * rem_g_after[t_end], stored in centipieces (BFDS0002).
                            let g0 = rem_g_after[step];
                            let y_after: f64 = if g0 == 0 {
                                0.0
                            } else {
                                let target_g = g0.saturating_sub(local_k as u16);
                                let mut t_end = n_pcs - 1;
                                for t in (step + 1)..n_pcs {
                                    if rem_g_after[t] <= target_g {
                                        t_end = t;
                                        break;
                                    }
                                }
                                (t_end - step) as f64 + 1.65 * (rem_g_after[t_end] as f64)
                            };
                            (y_after * 100.0).round().clamp(0.0, 65535.0) as u16
                        } else {
                            n_pcs.saturating_sub(step) as u16
                        };
                        let nm = places.len() as u8;
                        let flags = if is_val { 1u8 } else { 0u8 };
                        body.extend_from_slice(&g.id.to_le_bytes());
                        body.extend_from_slice(&(step as u16).to_le_bytes());
                        body.extend_from_slice(&rem_pcs.to_le_bytes());
                        body.push(nm);
                        body.push(ti as u8);
                        body.push(flags);
                        body.push(0u8);

                        for &fp in places.iter() {
                            let mut b2 = b;
                            let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                            let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                            let rem2 = rem_g.saturating_sub(ds2 as u16);
                            if post_spawn && rem2 > 0 {
                                spawn_crn_cheese(&mut b2, rem2, l2, &crn_holes);
                            }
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
                            let (rec_l, rec_ds) = if post_spawn { (0u8, 0u8) } else { (l2, ds2) };
                            pack_move_rec(body, &b2, rem2, held2, next5, bag_mask, rec_l, rec_ds);
                            if let Some(bc4) = bc4_opt {
                                let rem_vis = if q_start < vis_q.len() { &vis_q[q_start..] } else { &[] };
                                let in_hand2 = held2.or_else(|| rem_vis.first().copied());
                                let avail2 = avail_mask_from_vis(held2, rem_vis, bag_mask);
                                let base_v = bc4.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2) as f32 * 0.01;
                                body.extend_from_slice(&base_v.to_le_bytes());
                            }
                        }
                        *n_decs += 1;
                        if is_val {
                            *n_val += 1;
                        }
                    }
                }

                let (mut b_next, ds) = if mv[2] == 255 {
                    let ov = g
                        .overrides
                        .iter()
                        .find(|(st, _, _, _)| *st as usize == step)
                        .expect("override must exist for rot==255");
                    let mut bn = FastBoard::empty();
                    bn.rows = ov.1;
                    bn.garbage_rows = ov.2;
                    for (r, &bits) in ov.3.iter().enumerate() {
                        bn.data[r] = 0xFC00 | (bits & 0x3FF);
                    }
                    (bn, mv[3])
                } else {
                    let (bn, _l, ds) = chosen_res.expect("replay move must match");
                    (bn, ds)
                };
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
    }
}

fn cmd_bfds_mix(
    polaris_json: &str,
    polaris_extra_json: Option<&str>,
    m5005_json: &str,
    out_bin: &str,
    polaris_rep: usize,
    post_spawn: bool,
) {
    let t0 = Instant::now();
    let p_games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(polaris_json).expect("read polaris")).expect("parse polaris");
    let e_games: Vec<CompactGame> = if let Some(ep) = polaris_extra_json {
        serde_json::from_str(&fs::read_to_string(ep).expect("read polaris extra")).expect("parse extra")
    } else {
        Vec::new()
    };
    let m_games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(m5005_json).expect("read m5005")).expect("parse m5005");

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut body: Vec<u8> = Vec::with_capacity(256 * 1024 * 1024);
    let mut n_decs = 0u32;
    let mut n_val = 0u32;

    // Polaris main (124): 10% held-out val (gi % 10 == 0), train repeated `polaris_rep` times
    append_games_to_bfds(&p_games, true, polaris_rep, post_spawn, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    // Polaris extra (71): 100% train, repeated `polaris_rep` times (keeps val set 100% unchanged!)
    if !e_games.is_empty() {
        append_games_to_bfds(&e_games, false, polaris_rep, post_spawn, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    }
    // m5005 elite (233): 100% train
    append_games_to_bfds(&m_games, false, 1, post_spawn, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);

    let total_games = (p_games.len() + e_games.len() + m_games.len()) as u32;
    let f = File::create(out_bin).expect("create bfds");
    let mut w = BufWriter::new(f);
    w.write_all(b"BFDS0001").unwrap();
    w.write_all(&total_games.to_le_bytes()).unwrap();
    w.write_all(&n_decs.to_le_bytes()).unwrap();
    w.write_all(&body).unwrap();
    w.flush().unwrap();
    println!(
        "Exported BFDS0001 (post_spawn={}, mix polaris={}+{} x{} + m5005={}): {} decisions (train={}, val={}) -> {} ({:.1} MB) in {:.1}s",
        post_spawn,
        p_games.len(),
        e_games.len(),
        polaris_rep,
        m_games.len(),
        n_decs,
        n_decs - n_val,
        n_val,
        out_bin,
        (16 + body.len()) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
}

fn cmd_bfds_mix4(
    polaris_json: &str,
    polaris_extra_json: &str,
    polaris_new_json: &str,
    m5005_json: &str,
    out_bin: &str,
    polaris_rep: usize,
) {
    let t0 = Instant::now();
    let p_games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(polaris_json).expect("read polaris")).expect("parse polaris");
    let e_games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(polaris_extra_json).expect("read polaris extra")).expect("parse extra");
    let n_games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(polaris_new_json).expect("read polaris new")).expect("parse new");
    let m_games: Vec<CompactGame> = if m5005_json == "none" {
        Vec::new()
    } else {
        serde_json::from_str(&fs::read_to_string(m5005_json).expect("read m5005")).expect("parse m5005")
    };

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut body: Vec<u8> = Vec::with_capacity(512 * 1024 * 1024);
    let mut n_decs = 0u32;
    let mut n_val = 0u32;

    // Polaris main (124): exact same 10% held-out val (gi % 10 == 0 = 2,142 val decs!)
    append_games_to_bfds(&p_games, true, polaris_rep, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    // Polaris extra (71) + new (589): 100% train (zero overlap with val!)
    append_games_to_bfds(&e_games, false, polaris_rep, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    append_games_to_bfds(&n_games, false, polaris_rep, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    if !m_games.is_empty() {
        append_games_to_bfds(&m_games, false, 1, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    }

    let total_games = (p_games.len() + e_games.len() + n_games.len() + m_games.len()) as u32;
    let f = File::create(out_bin).expect("create bfds");
    let mut w = BufWriter::new(f);
    w.write_all(b"BFDS0001").unwrap();
    w.write_all(&total_games.to_le_bytes()).unwrap();
    w.write_all(&n_decs.to_le_bytes()).unwrap();
    w.write_all(&body).unwrap();
    w.flush().unwrap();
    println!(
        "Exported BFDS0001 (mix4 polaris={}+{}+{} x{} + m5005={}): {} decisions (train={}, val={}) -> {} ({:.1} MB) in {:.1}s",
        p_games.len(),
        e_games.len(),
        n_games.len(),
        polaris_rep,
        m_games.len(),
        n_decs,
        n_decs - n_val,
        n_val,
        out_bin,
        (16 + body.len()) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
}

fn cmd_bfds_hto(
    val_source_json: &str,
    hto_train_json: &str,
    m5005_json: &str,
    out_bin: &str,
    hto_rep: usize,
) {
    let t0 = Instant::now();
    // Strictly extract ONLY the 13 untouched held-out val games (gi % 10 == 0) from val_source_json!
    let p_all: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(val_source_json).expect("read val source")).expect("parse val source");
    let val_only: Vec<CompactGame> = p_all
        .into_iter()
        .enumerate()
        .filter(|(gi, _)| gi % 10 == 0)
        .map(|(_, g)| g)
        .collect();
    let hto_games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(hto_train_json).expect("read hto")).expect("parse hto");
    let m_games: Vec<CompactGame> = if m5005_json == "none" {
        Vec::new()
    } else {
        serde_json::from_str(&fs::read_to_string(m5005_json).expect("read m5005")).expect("parse m5005")
    };

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut body: Vec<u8> = Vec::with_capacity(512 * 1024 * 1024);
    let mut n_decs = 0u32;
    let mut n_val = 0u32;

    // 1. Exact 13 held-out val games: force is_val = true by passing val_mod10=true on a 1-element slice per game
    for vg in &val_only {
        append_games_to_bfds(std::slice::from_ref(vg), true, 1, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    }
    // 2. Safe-HTO train games (771): 100% train
    append_games_to_bfds(&hto_games, false, hto_rep, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    // 3. Optional m5005 (233): 100% train
    if !m_games.is_empty() {
        append_games_to_bfds(&m_games, false, 1, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, 0);
    }

    let total_games = (val_only.len() + hto_games.len() + m_games.len()) as u32;
    let f = File::create(out_bin).expect("create bfds");
    let mut w = BufWriter::new(f);
    w.write_all(b"BFDS0001").unwrap();
    w.write_all(&total_games.to_le_bytes()).unwrap();
    w.write_all(&n_decs.to_le_bytes()).unwrap();
    w.write_all(&body).unwrap();
    w.flush().unwrap();
    println!(
        "Exported BFDS0001 (hto val_only={} + hto_train={} x{} + m5005={}): {} decisions (train={}, val={}) -> {} ({:.1} MB) in {:.1}s",
        val_only.len(),
        hto_games.len(),
        hto_rep,
        m_games.len(),
        n_decs,
        n_decs - n_val,
        n_val,
        out_bin,
        (16 + body.len()) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
}

fn cmd_bfds_hto_dagger(val_source_json: &str, out_bin: &str, sources: &[String], local_k: usize) {
    let t0 = Instant::now();
    // Strictly extract ONLY the 13 untouched held-out val games (gi % 10 == 0) from val_source_json!
    let p_all: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(val_source_json).expect("read val source")).expect("parse val source");
    let val_only: Vec<CompactGame> = p_all
        .into_iter()
        .enumerate()
        .filter(|(gi, _)| gi % 10 == 0)
        .map(|(_, g)| g)
        .collect();

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut body: Vec<u8> = Vec::with_capacity(640 * 1024 * 1024);
    let mut n_decs = 0u32;
    let mut n_val = 0u32;
    let mut total_games = val_only.len() as u32;

    // 1. Exact 13 held-out val games: force is_val = true
    for vg in &val_only {
        append_games_to_bfds(std::slice::from_ref(vg), true, 1, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, local_k);
    }

    // 2. Multi-source train files formatted as "path/to/file.json:rep"
    let mut summary_parts = Vec::new();
    for spec in sources {
        let (path, rep) = match spec.rsplit_once(':') {
            Some((p, r)) => (p, r.parse::<usize>().expect("parse rep")),
            None => (spec.as_str(), 1usize),
        };
        let games: Vec<CompactGame> =
            serde_json::from_str(&fs::read_to_string(path).expect("read source")).expect("parse source");
        let before = n_decs;
        append_games_to_bfds(&games, false, rep, false, None, &fst, &mut pgen, &mut places, &mut body, &mut n_decs, &mut n_val, local_k);
        total_games += games.len() as u32;
        summary_parts.push(format!("{}({}g x{} -> {}d)", path, games.len(), rep, n_decs - before));
    }

    let magic: &[u8; 8] = if local_k > 0 { b"BFDS0002" } else { b"BFDS0001" };
    let f = File::create(out_bin).expect("create bfds");
    let mut w = BufWriter::new(f);
    w.write_all(magic).unwrap();
    w.write_all(&total_games.to_le_bytes()).unwrap();
    w.write_all(&n_decs.to_le_bytes()).unwrap();
    w.write_all(&body).unwrap();
    w.flush().unwrap();
    println!(
        "Exported {} (hto_dagger local_k={} val_only={} + [{}]): {} decisions (train={}, val={}) -> {} ({:.1} MB) in {:.1}s",
        std::str::from_utf8(magic).unwrap(),
        local_k,
        val_only.len(),
        summary_parts.join(", "),
        n_decs,
        n_decs - n_val,
        n_val,
        out_bin,
        (16 + body.len()) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
}

fn mirror_board(b: &FastBoard) -> FastBoard {
    let mut out = FastBoard::empty();
    out.rows = b.rows;
    out.garbage_rows = b.garbage_rows;
    for r in 0..b.rows as usize {
        let row = b.data[r] & 0x3FF;
        let mut rev = 0u16;
        for c in 0..10 {
            if (row & (1u16 << c)) != 0 {
                rev |= 1u16 << (9 - c);
            }
        }
        out.data[r] = 0xFC00 | rev;
    }
    out
}

#[inline]
fn mirror_piece(p: u8) -> u8 {
    match p {
        3 => 4, // S -> Z
        4 => 3, // Z -> S
        5 => 6, // J -> L
        6 => 5, // L -> J
        x => x,
    }
}

fn cmd_audit_hflip(polaris_json: &str, max_games: usize) {
    let games: Vec<CompactGame> =
        serde_json::from_str(&fs::read_to_string(polaris_json).expect("read polaris")).expect("parse");
    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut m_places = Vec::with_capacity(128);

    let mut total_decs = 0usize;
    let mut target_legal = 0usize;
    let mut total_cands = 0usize;
    let mut cands_legal = 0usize;
    let mut per_piece_tot = [0usize; 7];
    let mut per_piece_ok = [0usize; 7];

    for g in games.iter().take(max_games) {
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

        let mut hold: Option<u8> = None;
        let mut q_pos = 0usize;
        let mut hole_cur = 0usize;

        for &mv in &g.moves {
            let vis_end = (q_pos + 6).min(q.len());
            let vis_q = &q[q_pos..vis_end];
            let cur0 = vis_q.first().copied();
            let c_h0 = if hold.is_some() { hold } else { vis_q.get(1).copied() };

            pgen.generate_for_state(&fst, &b, cur0, c_h0, &mut places);
            let mb = mirror_board(&b);
            let m_cur0 = cur0.map(mirror_piece);
            let m_ch0 = c_h0.map(mirror_piece);
            pgen.generate_for_state(&fst, &mb, m_cur0, m_ch0, &mut m_places);

            // Build set of legal post-placement boards on mirrored state
            let mut m_boards: Vec<(bool, u8, u8, FastBoard)> = Vec::with_capacity(m_places.len());
            for &mfp in &m_places {
                let mut mb2 = mb;
                let mo = &fst.shapes[mfp.color_idx as usize].orients[mfp.tf.2 as usize];
                let (ml, mds, _) = mb2.place_and_sift(mo, mfp.norm_i, mfp.norm_j);
                m_boards.push((mfp.did_hold, ml, mds, mb2));
            }

            let mut chosen_next: Option<FastBoard> = None;
            for &fp in &places {
                let mut b2 = b;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                let is_target = fp.did_hold as u8 == mv[0]
                    && fp.color_idx == mv[1]
                    && fp.tf.2 as u8 == mv[2]
                    && fp.norm_i as u8 == mv[3]
                    && fp.norm_j as u8 == mv[4];
                if is_target {
                    chosen_next = Some(b2);
                }
                let mb2_exp = mirror_board(&b2);
                let ok = m_boards.iter().any(|&(dh, ml, mds, ref mb_cand)| {
                    dh == fp.did_hold && ml == l2 && mds == ds2 && boards_equal(mb_cand, &mb2_exp)
                });
                total_cands += 1;
                per_piece_tot[fp.color_idx as usize] += 1;
                if ok {
                    cands_legal += 1;
                    per_piece_ok[fp.color_idx as usize] += 1;
                }
                if is_target {
                    total_decs += 1;
                    if ok {
                        target_legal += 1;
                    }
                }
            }

            let mut b_next = chosen_next.expect("replay move must match");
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

    println!(
        "HFlip SRS Legality Audit ({} games, {} decisions, {} candidate moves):",
        max_games.min(games.len()),
        total_decs,
        total_cands
    );
    println!(
        "  Target moves legal under mirrored SRS    : {}/{} ({:.3}%)",
        target_legal,
        total_decs,
        100.0 * target_legal as f64 / total_decs.max(1) as f64
    );
    println!(
        "  Candidate moves legal under mirrored SRS : {}/{} ({:.3}%)",
        cands_legal,
        total_cands,
        100.0 * cands_legal as f64 / total_cands.max(1) as f64
    );
    let names = ["I", "O", "T", "S", "Z", "J", "L"];
    for p in 0..7 {
        println!(
            "    Piece {}: {}/{} ({:.3}%)",
            names[p],
            per_piece_ok[p],
            per_piece_tot[p],
            100.0 * per_piece_ok[p] as f64 / per_piece_tot[p].max(1) as f64
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("pack") => cmd_pack(&args[2], &args[3], 0),
        Some("pack_extra71") => cmd_pack(&args[2], &args[3], 1),
        Some("pack_all") => cmd_pack(&args[2], &args[3], 2),
        Some("pack_m5005") => cmd_pack_m5005(&args[2], &args[3]),
        Some("audit_hflip") => {
            let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(25);
            cmd_audit_hflip(&args[2], n);
        }
        Some("bfds") => cmd_bfds(&args[2], &args[3], None),
        Some("bfds2") => {
            let model_path = args.get(4).map(|s| s.as_str()).unwrap_or("models/spatial_bc4.txt");
            let mut bc4 = SpatialValueModel::load_from_file(model_path).expect("load bc4");
            bc4.prepare_fast();
            cmd_bfds(&args[2], &args[3], Some(&bc4));
        }
        Some("bfds_mix") => {
            let rep: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2);
            cmd_bfds_mix(&args[2], None, &args[3], &args[4], rep, false);
        }
        Some("bfds_mix3") => {
            let rep: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2);
            cmd_bfds_mix(&args[2], Some(&args[3]), &args[4], &args[5], rep, false);
        }
        Some("bfds_mix3_post") => {
            let rep: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2);
            cmd_bfds_mix(&args[2], Some(&args[3]), &args[4], &args[5], rep, true);
        }
        Some("bfds_mix4") => {
            let rep: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(1);
            cmd_bfds_mix4(&args[2], &args[3], &args[4], &args[5], &args[6], rep);
        }
        Some("bfds_hto") => {
            let rep: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(1);
            cmd_bfds_hto(&args[2], &args[3], &args[4], &args[5], rep);
        }
        Some("bfds_hto_dagger") => {
            cmd_bfds_hto_dagger(&args[2], &args[3], &args[4..], 0);
        }
        Some("bfds_hto_dagger_k") => {
            let local_k: usize = args[2].parse().expect("parse local_k");
            cmd_bfds_hto_dagger(&args[3], &args[4], &args[5..], local_k);
        }
        _ => eprintln!("usage: export_polaris_bfds <pack|pack_extra71|pack_all|pack_m5005|audit_hflip|bfds|bfds2|bfds_mix|bfds_mix3|bfds_mix3_post|bfds_mix4|bfds_hto|bfds_hto_dagger|bfds_hto_dagger_k> ..."),
    }
}
