use blockfish::{
    ai::fast::{color_to_idx, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
    Color,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::convert::{TryFrom, TryInto};
use std::time::Instant;

#[derive(Deserialize)]
struct CompactGame {
    id: u64,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
    moves: Vec<[u8; 6]>,
}

#[derive(Clone)]
struct SvEntry {
    board_key: ([u16; 16], u8, u8, Option<u8>, u8, u8), // (rows0..16, rows, g_rows, held, lines, ds)
    v_search: f32,
}

fn load_bfsv_map(path: &str) -> HashMap<(u32, u16), Vec<SvEntry>> {
    let data = std::fs::read(path).expect("read BFSV0001");
    assert!(data.len() >= 16 && &data[0..8] == b"BFSV0001");
    let n_decs = u32::from_le_bytes(data[12..16].try_into().unwrap());
    let mut map: HashMap<(u32, u16), Vec<SvEntry>> = HashMap::with_capacity(n_decs as usize);
    let mut off = 16usize;
    for _ in 0..n_decs {
        if off + 12 > data.len() {
            break;
        }
        let seed = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let step = u16::from_le_bytes(data[off + 4..off + 6].try_into().unwrap());
        let n_cands = data[off + 8] as usize;
        off += 12;
        let mut entries = Vec::with_capacity(n_cands);
        for _ in 0..n_cands {
            let rec = &data[off..off + 48];
            off += 48;
            let mut rows16 = [0u16; 16];
            let rows = rec[32];
            let g_rows = rec[33];
            for r in 0..16 {
                rows16[r] = u16::from_le_bytes([rec[2 * r], rec[2 * r + 1]]) & 0x3FF;
            }
            let held = if rec[35] < 7 { Some(rec[35]) } else { None };
            let lines = rec[42];
            let ds = rec[43];
            let v_search = f32::from_le_bytes(rec[44..48].try_into().unwrap());
            entries.push(SvEntry {
                board_key: (rows16, rows, g_rows, held, lines, ds),
                v_search,
            });
        }
        entries.sort_by(|a, b| a.v_search.partial_cmp(&b.v_search).unwrap());
        map.insert((seed, step), entries);
    }
    map
}

fn board_after_key(b: &FastBoard, held: Option<u8>, lines: u8, ds: u8) -> ([u16; 16], u8, u8, Option<u8>, u8, u8) {
    let mut rows16 = [0u16; 16];
    for r in 0..16 {
        if r < b.rows as usize {
            rows16[r] = b.data[r] & 0x3FF;
        }
    }
    (rows16, b.rows, b.garbage_rows, held, lines, ds)
}

fn spawn_cheese_exact(
    b: &mut FastBoard,
    rem_g: u16,
    lines_cleared: u8,
    spawn_holes: &[u8],
    spawn_cursor: &mut usize,
) -> bool {
    let target_g: usize = if lines_cleared > 0 { 4 } else { 9 };
    let g = b.garbage_rows as usize;
    let unspawned = (rem_g as usize).saturating_sub(g);
    let num = target_g.saturating_sub(g).min(unspawned);
    if num == 0 {
        return true;
    }
    let old_rows = b.rows as usize;
    if old_rows + num >= 24 {
        return false;
    }
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        if *spawn_cursor >= spawn_holes.len() {
            return false;
        }
        let h = spawn_holes[*spawn_cursor];
        *spawn_cursor += 1;
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    true
}

#[derive(Clone)]
struct StepState {
    step: usize,
    board: FastBoard,
    rem_g: u16,
    held: Option<u8>,
    q_pos: usize,
    spawn_cursor: usize,
    ds_cleared: u8,
    lines_cleared: u8,
}

fn replay_game(g: &CompactGame, fst: &FastShapeTable) -> Vec<StepState> {
    let pieces: Vec<u8> = g
        .pieces
        .chars()
        .map(|ch| color_to_idx(Color::try_from(ch).expect("piece char")) as u8)
        .collect();
    let mut b = FastBoard::empty();
    for (r, &h) in g.init_holes.iter().enumerate() {
        b.data[r] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = g.init_holes.len() as u8;
    b.garbage_rows = g.init_holes.len() as u8;

    let mut rem_g = 100u16;
    let mut held: Option<u8> = None;
    let mut q_pos = 0usize;
    let mut spawn_cursor = 0usize;
    let mut states = Vec::with_capacity(g.moves.len());

    for (step, mv) in g.moves.iter().enumerate() {
        let did_hold = mv[0] != 0;
        let color_idx = mv[1];
        let rot = mv[2];
        let norm_i = mv[3] as i16;
        let norm_j = mv[4] as i16;
        let spawn_after = mv[5] as usize;

        let b_before = b;
        let rem_before = rem_g;
        let held_before = held;
        let q_before = q_pos;
        let sc_before = spawn_cursor;

        let o = &fst.shapes[color_idx as usize].orients[rot as usize];
        let (lines, ds, _) = b.place_and_sift(o, norm_i, norm_j);
        rem_g = rem_g.saturating_sub(ds as u16);

        if did_hold {
            if held.is_some() {
                held = Some(pieces[q_pos]);
                q_pos += 1;
            } else {
                held = Some(pieces[q_pos]);
                q_pos += 2;
            }
        } else {
            q_pos += 1;
        }

        if spawn_after > 0 {
            let old_rows = b.rows as usize;
            for r in (0..old_rows).rev() {
                b.data[r + spawn_after] = b.data[r];
            }
            for k in 0..spawn_after {
                let h = g.spawn_holes[spawn_cursor];
                spawn_cursor += 1;
                b.data[spawn_after - 1 - k] = 0xFFFFu16 & !(1u16 << h);
            }
            b.rows = (old_rows + spawn_after) as u8;
            b.garbage_rows = b.garbage_rows.saturating_add(spawn_after as u8);
        }

        states.push(StepState {
            step,
            board: b_before,
            rem_g: rem_before,
            held: held_before,
            q_pos: q_before,
            spawn_cursor: sc_before,
            ds_cleared: ds,
            lines_cleared: lines,
        });
    }
    assert_eq!(rem_g, 0, "game {} replay did not finish at rem_g=0 (got {})", g.id, rem_g);
    states
}

/// Fast heuristic for endgame beam prioritization (lower = closer to clearing all garbage).
#[inline]
fn endgame_score(b: &FastBoard, rem_g: u16) -> i32 {
    let g = b.garbage_rows as usize;
    let mut blocks_over_h1 = 0i32;
    let mut cells_above = 0i32;
    if g > 0 {
        let h1 = (!b.data[g - 1] & 0x3FF).trailing_zeros();
        if h1 < 10 {
            let mask = 1u16 << h1;
            for r in g..b.rows as usize {
                let row = b.data[r] & 0x3FF;
                cells_above += row.count_ones() as i32;
                if (row & mask) != 0 {
                    blocks_over_h1 += 1;
                }
            }
        }
    }
    (rem_g as i32) * 100 + blocks_over_h1 * 25 + cells_above * 2
}

#[derive(Clone)]
struct SearchNode {
    board: FastBoard,
    rem_g: u16,
    held: Option<u8>,
    q_pos: usize,
    spawn_cursor: usize,
    first_after_key: ([u16; 16], u8, u8, Option<u8>, u8, u8),
    first_ds: u8,
    score: i32,
}

/// Deduplicated wide-beam shortest-completion solver up to `max_depth` pieces.
/// Returns `Some((opt_pieces, first_after_key, first_ds))` if a completion in `<= max_depth` pieces exists.
fn solve_shorter(
    st: &StepState,
    pieces: &[u8],
    spawn_holes: &[u8],
    max_depth: usize,
    beam_w: usize,
    fst: &FastShapeTable,
    fgen: &mut FastPlaceGen,
) -> Option<(usize, ([u16; 16], u8, u8, Option<u8>, u8, u8), u8)> {
    if max_depth == 0 || st.rem_g == 0 {
        return None;
    }
    let mut frontier: Vec<SearchNode> = Vec::new();
    let mut next_frontier: Vec<SearchNode> = Vec::new();
    let mut places: Vec<FastPlace> = Vec::with_capacity(96);

    // Depth 1 expansion from root
    if st.q_pos >= pieces.len() {
        return None;
    }
    let cur0 = Some(pieces[st.q_pos]);
    let hold_c = st.held.or_else(|| pieces.get(st.q_pos + 1).copied());
    fgen.generate_for_state(fst, &st.board, cur0, hold_c, &mut places);

    let mut seen: HashSet<([u16; 16], u8, u8, u16, Option<u8>, usize)> = HashSet::new();

    for fp in &places {
        let mut b2 = st.board;
        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
        let (lines, ds, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
        let rem2 = st.rem_g.saturating_sub(ds as u16);
        let (held2, q2) = if fp.did_hold {
            if st.held.is_some() {
                (cur0, st.q_pos + 1)
            } else {
                (cur0, st.q_pos + 2)
            }
        } else {
            (st.held, st.q_pos + 1)
        };
        let akey = board_after_key(&b2, held2, lines, ds);
        if rem2 == 0 {
            return Some((1, akey, ds));
        }
        // Lower bound pruning: max 4 garbage lines cleared per remaining piece
        if (rem2 as usize) > (max_depth - 1) * 4 {
            continue;
        }
        let mut sc2 = st.spawn_cursor;
        if !spawn_cheese_exact(&mut b2, rem2, lines, spawn_holes, &mut sc2) {
            continue;
        }
        let mut r16 = [0u16; 16];
        for r in 0..16.min(b2.rows as usize) {
            r16[r] = b2.data[r] & 0x3FF;
        }
        let dkey = (r16, b2.rows, b2.garbage_rows, rem2, held2, q2);
        if seen.insert(dkey) {
            let sc = endgame_score(&b2, rem2);
            frontier.push(SearchNode {
                board: b2,
                rem_g: rem2,
                held: held2,
                q_pos: q2,
                spawn_cursor: sc2,
                first_after_key: akey,
                first_ds: ds,
                score: sc,
            });
        }
    }

    for depth in 2..=max_depth {
        if frontier.is_empty() {
            break;
        }
        next_frontier.clear();
        seen.clear();
        let rem_plies = max_depth - depth;

        for node in &frontier {
            if node.q_pos >= pieces.len() {
                continue;
            }
            let cur = Some(pieces[node.q_pos]);
            let hc = node.held.or_else(|| pieces.get(node.q_pos + 1).copied());
            fgen.generate_for_state(fst, &node.board, cur, hc, &mut places);
            for fp in &places {
                let mut b2 = node.board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (lines, ds, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                let rem2 = node.rem_g.saturating_sub(ds as u16);
                if rem2 == 0 {
                    return Some((depth, node.first_after_key, node.first_ds));
                }
                if (rem2 as usize) > rem_plies * 4 {
                    continue;
                }
                let (held2, q2) = if fp.did_hold {
                    if node.held.is_some() {
                        (cur, node.q_pos + 1)
                    } else {
                        (cur, node.q_pos + 2)
                    }
                } else {
                    (node.held, node.q_pos + 1)
                };
                let mut sc2 = node.spawn_cursor;
                if !spawn_cheese_exact(&mut b2, rem2, lines, spawn_holes, &mut sc2) {
                    continue;
                }
                let mut r16 = [0u16; 16];
                for r in 0..16.min(b2.rows as usize) {
                    r16[r] = b2.data[r] & 0x3FF;
                }
                let dkey = (r16, b2.rows, b2.garbage_rows, rem2, held2, q2);
                if seen.insert(dkey) {
                    let sc = endgame_score(&b2, rem2);
                    next_frontier.push(SearchNode {
                        board: b2,
                        rem_g: rem2,
                        held: held2,
                        q_pos: q2,
                        spawn_cursor: sc2,
                        first_after_key: node.first_after_key,
                        first_ds: node.first_ds,
                        score: sc,
                    });
                }
            }
        }
        if next_frontier.len() > beam_w {
            next_frontier.select_nth_unstable_by_key(beam_w, |n| n.score);
            next_frontier.truncate(beam_w);
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
    None
}

fn main() {
    let t0 = Instant::now();
    let fst = FastShapeTable::new_srs();
    let mut fgen = FastPlaceGen::new();

    let sv_map = load_bfsv_map("data/champ_sv_b02.bin");
    let json_files = [
        "data/champ_selfplay_b04.json", // 24 lossless fp16 --fast games (matched with champ_sv_b02.bin!)
        "data/champ_selfplay_b01.json",
        "data/champ_selfplay_b02.json",
        "data/champ_selfplay_b03.json",
    ];

    let beam_w: usize = std::env::var("ENDGAME_BEAM_W")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let back_window: usize = std::env::var("BACK_WINDOW")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);

    // Aggregate counters
    let mut total_games = 0usize;
    let mut total_states_checked = 0usize;
    let mut games_with_shorter_endgame = 0usize;
    let mut games_with_legal_100_miss = 0usize;
    let mut sum_best_saved_per_game = 0usize;
    let mut sum_legal_100_saved_per_game = 0usize;

    // Last-0ds specific stats
    let mut last_0ds_checked = 0usize;
    let mut last_0ds_shorter = 0usize;
    let mut last_0ds_legal_100 = 0usize;
    let mut last_0ds_saved_sum = 0usize;

    // 4-axis attribution on the 24 fp16 games (with champ_sv_b02.bin)
    let mut fp16_mistakes = 0usize;
    let mut fp16_legal_100 = 0usize;
    let mut attr_beyond_h8 = 0usize;
    let mut attr_pruned_before_pimc = 0usize;
    let mut attr_in_pimc_internal_prune = 0usize; // in active_roots, C_opt<=8, but V_8ply(a_opt) > C_opt + 0.5
    let mut attr_in_pimc_eval_rank = 0usize;      // in active_roots, C_opt<=8, V_8ply(a_opt) <= C_opt + 0.5, yet ranked below a_champ
    let mut attr_no_sv_rec = 0usize;

    // Same 4-axis breakdown strictly for 100%-legally-visible (C_opt <= 6 && unspawned == 0)
    let mut leg_pruned_before_pimc = 0usize;
    let mut leg_in_pimc_internal_prune = 0usize;
    let mut leg_in_pimc_eval_rank = 0usize;
    let mut leg_no_sv_rec = 0usize;

    println!("=== Endgame Backward Optimization & Search Failure Diagnosis (W={}) ===", beam_w);
    println!("Scanning backward from end / last 0ds move across all 46 Champion games...\n");

    let mut sample_cases: Vec<String> = Vec::new();

    for path in &json_files {
        let raw = std::fs::read_to_string(path).expect("read json");
        let games: Vec<CompactGame> = serde_json::from_str(&raw).expect("parse json");
        let is_fp16_sv = *path == "data/champ_selfplay_b04.json";

        for g in &games {
            total_games += 1;
            let states = replay_game(g, &fst);
            let total_pcs = states.len();
            let pieces: Vec<u8> = g
                .pieces
                .chars()
                .map(|ch| color_to_idx(Color::try_from(ch).unwrap()) as u8)
                .collect();

            // Find last 0ds move
            let last_0ds_step = states
                .iter()
                .rposition(|s| s.ds_cleared == 0)
                .unwrap_or(total_pcs.saturating_sub(1));

            // Search backward from `total_pcs - 2` down to `min(last_0ds_step, total_pcs - back_window)`
            let start_t = total_pcs
                .saturating_sub(back_window)
                .min(last_0ds_step.saturating_sub(2));
            let mut best_saved_game = 0usize;
            let mut best_legal100_saved_game = 0usize;

            for t in (start_t..total_pcs.saturating_sub(1)).rev() {
                let st = &states[t];
                let c_champ = total_pcs - t;
                if c_champ > 20 {
                    continue;
                }
                total_states_checked += 1;
                let is_last_0ds = t == last_0ds_step;
                if is_last_0ds {
                    last_0ds_checked += 1;
                }

                let unspawned = st.rem_g.saturating_sub(st.board.garbage_rows as u16);
                if let Some((c_opt, opt_akey, opt_ds)) =
                    solve_shorter(st, &pieces, &g.spawn_holes, c_champ - 1, beam_w, &fst, &mut fgen)
                {
                    let saved = c_champ - c_opt;
                    let legal_100 = c_opt <= 6 && unspawned == 0;
                    if saved > best_saved_game {
                        best_saved_game = saved;
                    }
                    if legal_100 && saved > best_legal100_saved_game {
                        best_legal100_saved_game = saved;
                    }
                    if is_last_0ds {
                        last_0ds_shorter += 1;
                        last_0ds_saved_sum += saved;
                        if legal_100 {
                            last_0ds_legal_100 += 1;
                        }
                    }

                    // 4-axis diagnosis on the 24 fp16 games (with champ_sv_b02.bin)
                    if is_fp16_sv {
                        fp16_mistakes += 1;
                        if legal_100 {
                            fp16_legal_100 += 1;
                        }
                        let key = (g.id as u32, t as u16);
                        if c_opt > 8 {
                            attr_beyond_h8 += 1;
                        }
                        let diag_tag: String;
                        if let Some(sv_list) = sv_map.get(&key) {
                            let v_champ = sv_list[0].v_search;
                            if let Some((rank, entry)) = sv_list
                                .iter()
                                .enumerate()
                                .find(|(_, e)| e.board_key == opt_akey)
                            {
                                if c_opt <= 8 && entry.v_search > (c_opt as f32) + 0.50 {
                                    attr_in_pimc_internal_prune += 1;
                                    if legal_100 {
                                        leg_in_pimc_internal_prune += 1;
                                    }
                                    diag_tag = format!(
                                        "IN_PIMC_PRUNED(rank=#{}/{}, V_opt={:.2} vs C_opt={}, V_ch={:.2})",
                                        rank + 1, sv_list.len(), entry.v_search, c_opt, v_champ
                                    );
                                } else {
                                    attr_in_pimc_eval_rank += 1;
                                    if legal_100 {
                                        leg_in_pimc_eval_rank += 1;
                                    }
                                    diag_tag = format!(
                                        "IN_PIMC_RANKED(rank=#{}/{}, dV={:+.2}, V_opt={:.2} vs V_ch={:.2}, H={})",
                                        rank + 1, sv_list.len(), entry.v_search - v_champ, entry.v_search, v_champ, if c_opt > 8 { ">8" } else { "<=8" }
                                    );
                                }
                            } else {
                                attr_pruned_before_pimc += 1;
                                if legal_100 {
                                    leg_pruned_before_pimc += 1;
                                }
                                diag_tag = format!(
                                    "PRUNED_BEFORE_PIMC(not in {} roots, V_ch={:.2}, H={})",
                                    sv_list.len(), v_champ, if c_opt > 8 { ">8" } else { "<=8" }
                                );
                            }
                        } else {
                            attr_no_sv_rec += 1;
                            if legal_100 {
                                leg_no_sv_rec += 1;
                            }
                            diag_tag = format!("NO_SV_REC(rem_g={}, C_opt={})", st.rem_g, c_opt);
                        }

                        if sample_cases.len() < 20 {
                            sample_cases.push(format!(
                                "  seed={} step={:3} (rem_g={:2}, unsp={:2}, last0ds={:5}, leg100={:5}) | C_ch={:2} -> C_opt={:2} (-{}) | ds_ch={} ds_opt={} | {}",
                                g.id, t, st.rem_g, unspawned, is_last_0ds, legal_100, c_champ, c_opt, saved, st.ds_cleared, opt_ds, diag_tag
                            ));
                        }
                    }
                }
            }
            if best_saved_game > 0 {
                games_with_shorter_endgame += 1;
                sum_best_saved_per_game += best_saved_game;
            }
            if best_legal100_saved_game > 0 {
                games_with_legal_100_miss += 1;
                sum_legal_100_saved_per_game += best_legal100_saved_game;
            }
        }
    }

    println!("Completed in {:.1}s across {} Champion games ({} endgame states checked)\n", t0.elapsed().as_secs_f64(), total_games, total_states_checked);
    println!("--- 1. Endgame Mistake Prevalence (All 46 Champion Games) ---");
    println!(
        "  Games with >=1 shorter endgame solution (within last {} moves): {}/{} ({:.1}%), avg max saved = {:.2} pcs/game",
        back_window,
        games_with_shorter_endgame,
        total_games,
        100.0 * games_with_shorter_endgame as f64 / total_games as f64,
        sum_best_saved_per_game as f64 / total_games as f64
    );
    println!(
        "  Games with 100%-LEGALLY-VISIBLE miss (C_opt<=6 & unspawned==0): {}/{} ({:.1}%), avg max saved = {:.2} pcs/game",
        games_with_legal_100_miss,
        total_games,
        100.0 * games_with_legal_100_miss as f64 / total_games as f64,
        sum_legal_100_saved_per_game as f64 / total_games as f64
    );
    println!(
        "  At exact LAST 0ds move: {}/{} ({:.1}%) had a shorter solution (100%-legal: {}, avg saved when shorter: {:.2} pcs)",
        last_0ds_shorter,
        last_0ds_checked,
        100.0 * last_0ds_shorter as f64 / last_0ds_checked.max(1) as f64,
        last_0ds_legal_100,
        last_0ds_saved_sum as f64 / last_0ds_shorter.max(1) as f64
    );

    println!("\n--- 2. 4-Axis Search Failure Attribution (24 fp16 Champion Games x champ_sv_b02.bin) ---");
    println!("  Total endgame mistake states found: {} (of which 100%-legally-visible: {})", fp16_mistakes, fp16_legal_100);
    println!("  [All {} mistakes]:", fp16_mistakes);
    println!("    1. Beyond H=8 horizon (C_opt > 8)          : {:3} ({:5.1}%)", attr_beyond_h8, 100.0 * attr_beyond_h8 as f64 / fp16_mistakes.max(1) as f64);
    println!("    2. Pruned BEFORE PIMC (not in active_roots): {:3} ({:5.1}%)", attr_pruned_before_pimc, 100.0 * attr_pruned_before_pimc as f64 / fp16_mistakes.max(1) as f64);
    println!("    3. In PIMC, internal B=28/K=56 pruned line : {:3} ({:5.1}%)", attr_in_pimc_internal_prune, 100.0 * attr_in_pimc_internal_prune as f64 / fp16_mistakes.max(1) as f64);
    println!("    4. In PIMC, found clear but eval ranked <  : {:3} ({:5.1}%)", attr_in_pimc_eval_rank, 100.0 * attr_in_pimc_eval_rank as f64 / fp16_mistakes.max(1) as f64);
    println!("    5. No SV record (single/early-exit root)   : {:3} ({:5.1}%)", attr_no_sv_rec, 100.0 * attr_no_sv_rec as f64 / fp16_mistakes.max(1) as f64);

    println!("  [Strictly 100%-LEGALLY-VISIBLE {} mistakes (C_opt<=6 & unspawned==0)]:", fp16_legal_100);
    println!("    1. Pruned BEFORE PIMC (not in active_roots): {:3} ({:5.1}%)", leg_pruned_before_pimc, 100.0 * leg_pruned_before_pimc as f64 / fp16_legal_100.max(1) as f64);
    println!("    2. In PIMC, internal B=28/K=56 pruned line : {:3} ({:5.1}%)", leg_in_pimc_internal_prune, 100.0 * leg_in_pimc_internal_prune as f64 / fp16_legal_100.max(1) as f64);
    println!("    3. In PIMC, found clear but eval ranked <  : {:3} ({:5.1}%)", leg_in_pimc_eval_rank, 100.0 * leg_in_pimc_eval_rank as f64 / fp16_legal_100.max(1) as f64);
    println!("    4. No SV record (single/early-exit root)   : {:3} ({:5.1}%)", leg_no_sv_rec, 100.0 * leg_no_sv_rec as f64 / fp16_legal_100.max(1) as f64);

    println!("\n--- 3. Concrete Example Cases (up to 20) ---");
    for s in &sample_cases {
        println!("{}", s);
    }
}
