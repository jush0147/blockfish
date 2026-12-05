use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
        BagTracker, BeamConfig, FastAI, GameContext, Snapshot, SpatialValueModel,
    },
    BasicMatrix, Color,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::convert::{TryFrom, TryInto};
use std::sync::Arc;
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
    board_key: ([u16; 16], u8, u8, Option<u8>, u8, u8),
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

fn board_after_key(
    b: &FastBoard,
    held: Option<u8>,
    lines: u8,
    ds: u8,
) -> ([u16; 16], u8, u8, Option<u8>, u8, u8) {
    let mut rows16 = [0u16; 16];
    for r in 0..16 {
        if r < b.rows as usize {
            rows16[r] = b.data[r] & 0x3FF;
        }
    }
    (rows16, b.rows, b.garbage_rows, held, lines, ds)
}

#[inline]
fn stack_metrics(b: &FastBoard) -> (i32, i32) {
    let g = b.garbage_rows as usize;
    let mut blocks_over_h1 = 0i32;
    let mut cells_above = 0i32;
    if g > 0 {
        let h1 = (!b.data[g - 1] & 0x3FF).trailing_zeros();
        let mask = if h1 < 10 { 1u16 << h1 } else { 0 };
        for r in g..b.rows as usize {
            let row = b.data[r] & 0x3FF;
            cells_above += row.count_ones() as i32;
            if (row & mask) != 0 {
                blocks_over_h1 += 1;
            }
        }
    }
    (blocks_over_h1, cells_above)
}

fn spawn_cheese_exact(
    b: &mut FastBoard,
    rem_g: u16,
    lines_cleared: u8,
    spawn_holes: &[u8],
    spawn_cursor: &mut usize,
) -> Option<usize> {
    let target_g: usize = if lines_cleared > 0 { 4 } else { 9 };
    let g = b.garbage_rows as usize;
    let unspawned = (rem_g as usize).saturating_sub(g);
    let num = target_g.saturating_sub(g).min(unspawned);
    if num == 0 {
        return Some(0);
    }
    let old_rows = b.rows as usize;
    if old_rows + num >= 24 {
        return None;
    }
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        if *spawn_cursor >= spawn_holes.len() {
            return None;
        }
        let h = spawn_holes[*spawn_cursor];
        *spawn_cursor += 1;
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    Some(num)
}

fn spawn_cheese_crn(
    b: &mut FastBoard,
    rem_g: u16,
    lines_cleared: u8,
    holes: &[u8],
    hole_cursor: &mut usize,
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
    for r in (0..num).rev() {
        let hole = holes[*hole_cursor % holes.len()];
        *hole_cursor += 1;
        b.data[r] = 0xFC00 | (0x3FF & !(1u16 << hole));
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    true
}

#[inline]
fn next_u64(rng: &mut u64) -> u64 {
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *rng
}

fn gen_crn_pieces(bag_mask: u8, n: usize, rng: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let mut cur_mask = if bag_mask == 0 { 0x7F } else { bag_mask & 0x7F };
    while out.len() < n {
        let mut bag = Vec::with_capacity(7);
        for p in 0..7u8 {
            if (cur_mask & (1u8 << p)) != 0 {
                bag.push(p);
            }
        }
        for i in (1..bag.len()).rev() {
            let j = ((next_u64(rng) >> 32) as usize) % (i + 1);
            bag.swap(i, j);
        }
        out.extend_from_slice(&bag);
        cur_mask = 0x7F;
    }
    out.truncate(n);
    out
}

fn gen_crn_holes(init_prev_hole: Option<u8>, n: usize, rng: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let mut prev = init_prev_hole.unwrap_or_else(|| ((next_u64(rng) >> 32) as u8) % 10);
    if prev >= 10 {
        prev = 0;
    }
    for _ in 0..n {
        let off = (((next_u64(rng) >> 32) as u8) % 9) + 1;
        let hole = (prev + off) % 10;
        out.push(hole);
        prev = hole;
    }
    out
}

fn fastboard_to_basic_matrix(b: &FastBoard) -> BasicMatrix {
    let mut m = BasicMatrix::with_cols(10);
    for r in 0..b.rows as usize {
        let bits = b.data[r] & 0x3FF;
        if bits != 0 {
            for c in 0..10 {
                if (bits & (1u16 << c)) != 0 {
                    m.set((r as u16, c as u16));
                }
            }
        }
    }
    m
}

#[derive(Clone)]
struct AfterState {
    board_pre_spawn: FastBoard,
    rem_g: u16,
    held: Option<u8>,
    next5: [u8; 5],
    bag_mask: u8,
    lines: u8,
    ds: u8,
}

fn rollout_from_after(
    after: &AfterState,
    tail_pieces: &[u8],
    holes: &[u8],
    ai: &mut FastAI,
    fst: &FastShapeTable,
) -> (usize, bool) {
    let mut b = after.board_pre_spawn;
    let mut rem_g = after.rem_g;
    let mut hole_cursor = 0usize;
    if rem_g == 0 {
        return (0, false);
    }
    if !spawn_cheese_crn(&mut b, rem_g, after.lines, holes, &mut hole_cursor) {
        return (350, true);
    }
    let mut stream: Vec<u8> = Vec::with_capacity(5 + tail_pieces.len());
    for &p in &after.next5 {
        if p < 7 {
            stream.push(p);
        }
    }
    let n_vis_prefix = stream.len();
    stream.extend_from_slice(tail_pieces);

    let mut cur_bag_mask: u8 = if after.bag_mask == 0 {
        0x7F
    } else {
        after.bag_mask & 0x7F
    };
    let mut revealed_tail = 0usize;
    let mut held = after.held;
    let mut q_idx = 0usize;
    let mut pcs = 0usize;

    while rem_g > 0 && pcs < 320 {
        if q_idx + 6 > stream.len() {
            return (350, true);
        }
        let need_tail = (q_idx + 6).saturating_sub(n_vis_prefix);
        while revealed_tail < need_tail {
            let p = tail_pieces[revealed_tail];
            let bit = 1u8 << p;
            assert!((cur_bag_mask & bit) != 0, "bag_mask desync");
            cur_bag_mask &= !bit;
            if cur_bag_mask == 0 {
                cur_bag_mask = 0x7F;
            }
            revealed_tail += 1;
        }
        let queue: Vec<Color> = (0..6)
            .map(|k| idx_to_color(stream[q_idx + k] as usize))
            .collect();
        let snap = Snapshot {
            hold: held.map(|h| idx_to_color(h as usize)),
            queue,
            matrix: fastboard_to_basic_matrix(&b),
        };
        let ctx = GameContext {
            garbage_rows: Some(b.garbage_rows as u16),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(cur_bag_mask),
        };
        let res = match ai.best_move_with_ctx(&snap, ctx) {
            Some(r) => r,
            None => return (350, true),
        };
        let fp = res.best_place;
        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
        let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
        if fp.did_hold {
            if held.is_some() {
                held = Some(stream[q_idx]);
                q_idx += 1;
            } else {
                held = Some(stream[q_idx]);
                q_idx += 2;
            }
        } else {
            q_idx += 1;
        }
        pcs += 1;
        rem_g = rem_g.saturating_sub(ds as u16);
        if rem_g == 0 {
            return (pcs, false);
        }
        if !spawn_cheese_crn(&mut b, rem_g, lines, holes, &mut hole_cursor) {
            return (350, true);
        }
    }
    (350, true)
}

#[derive(Clone)]
struct StepState {
    board: FastBoard,
    rem_g: u16,
    held: Option<u8>,
    q_pos: usize,
    spawn_cursor: usize,
    bag_mask: u8,
    ds_cleared: u8,
    champ_after_key: ([u16; 16], u8, u8, Option<u8>, u8, u8),
    champ_after: AfterState,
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
    let mut bt = BagTracker::new();
    let mut states = Vec::with_capacity(g.moves.len());

    for mv in &g.moves {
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

        let vis_colors: Vec<Color> = (0..6)
            .filter_map(|k| pieces.get(q_before + k).map(|&p| idx_to_color(p as usize)))
            .collect();
        let bag_mask = bt.observe(held_before.map(|h| idx_to_color(h as usize)), &vis_colors);

        let o = &fst.shapes[color_idx as usize].orients[rot as usize];
        let (lines, ds, _) = b.place_and_sift(o, norm_i, norm_j);
        rem_g = rem_g.saturating_sub(ds as u16);

        let q_start = if did_hold {
            if held.is_some() {
                held = Some(pieces[q_pos]);
                q_pos += 1;
                1usize
            } else {
                held = Some(pieces[q_pos]);
                q_pos += 2;
                2usize
            }
        } else {
            q_pos += 1;
            1usize
        };
        let mut next5 = [7u8; 5];
        for k in 0..5 {
            if q_start + k < 6 && q_before + q_start + k < pieces.len() {
                next5[k] = pieces[q_before + q_start + k];
            }
        }
        let akey = board_after_key(&b, held, lines, ds);
        let champ_after = AfterState {
            board_pre_spawn: b,
            rem_g,
            held,
            next5,
            bag_mask,
            lines,
            ds,
        };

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
            board: b_before,
            rem_g: rem_before,
            held: held_before,
            q_pos: q_before,
            spawn_cursor: sc_before,
            bag_mask,
            ds_cleared: ds,
            champ_after_key: akey,
            champ_after,
        });
    }
    assert_eq!(rem_g, 0);
    states
}

#[derive(Clone)]
struct SegNode {
    board: FastBoard,
    rem_g: u16,
    held: Option<u8>,
    q_pos: usize,
    spawn_cursor: usize,
    spawned_total: usize,
    first_after_key: ([u16; 16], u8, u8, Option<u8>, u8, u8),
    first_after: AfterState,
    path_board_keys: Vec<([u16; 16], u8, u8, Option<u8>)>, // post-spawn state keys along path
    score: i32,
}

#[inline]
fn state_key(b: &FastBoard, held: Option<u8>) -> ([u16; 16], u8, u8, Option<u8>) {
    let mut r16 = [0u16; 16];
    for r in 0..16.min(b.rows as usize) {
        r16[r] = b.data[r] & 0x3FF;
    }
    (r16, b.rows, b.garbage_rows, held)
}

struct OptSol {
    c_opt: usize,
    spawned_total: usize,
    first_after_key: ([u16; 16], u8, u8, Option<u8>, u8, u8),
    first_after: AfterState,
    path_keys: Vec<([u16; 16], u8, u8, Option<u8>)>,
}

fn solve_shorter_segment(
    st: &StepState,
    target_rem_g: u16,
    max_bo: i32,
    max_cells: i32,
    pieces: &[u8],
    spawn_holes: &[u8],
    max_depth: usize,
    beam_w: usize,
    fst: &FastShapeTable,
    fgen: &mut FastPlaceGen,
) -> Option<OptSol> {
    if max_depth == 0 || st.rem_g <= target_rem_g || st.q_pos >= pieces.len() {
        return None;
    }
    let mut frontier: Vec<SegNode> = Vec::new();
    let mut next_frontier: Vec<SegNode> = Vec::new();
    let mut places: Vec<FastPlace> = Vec::with_capacity(96);
    let mut seen: HashSet<([u16; 16], u8, u8, u16, Option<u8>, usize)> = HashSet::new();

    let cur0 = Some(pieces[st.q_pos]);
    let hold_c = st.held.or_else(|| pieces.get(st.q_pos + 1).copied());
    fgen.generate_for_state(fst, &st.board, cur0, hold_c, &mut places);

    for fp in &places {
        let mut b2 = st.board;
        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
        let (lines, ds, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
        let rem2 = st.rem_g.saturating_sub(ds as u16);
        let (held2, q2, q_start) = if fp.did_hold {
            if st.held.is_some() {
                (cur0, st.q_pos + 1, 1usize)
            } else {
                (cur0, st.q_pos + 2, 2usize)
            }
        } else {
            (st.held, st.q_pos + 1, 1usize)
        };
        let akey = board_after_key(&b2, held2, lines, ds);
        if akey == st.champ_after_key {
            continue;
        }
        let mut next5 = [7u8; 5];
        for k in 0..5 {
            if q_start + k < 6 && st.q_pos + q_start + k < pieces.len() {
                next5[k] = pieces[st.q_pos + q_start + k];
            }
        }
        let first_after = AfterState {
            board_pre_spawn: b2,
            rem_g: rem2,
            held: held2,
            next5,
            bag_mask: st.bag_mask,
            lines,
            ds,
        };
        let mut sc2 = st.spawn_cursor;
        let sp = match spawn_cheese_exact(&mut b2, rem2, lines, spawn_holes, &mut sc2) {
            Some(n) => n,
            None => continue,
        };
        let sk = state_key(&b2, held2);
        let (bo, ca) = stack_metrics(&b2);
        if rem2 <= target_rem_g && bo <= max_bo && ca <= max_cells {
            return Some(OptSol {
                c_opt: 1,
                spawned_total: sp,
                first_after_key: akey,
                first_after,
                path_keys: vec![sk],
            });
        }
        if rem2.saturating_sub(target_rem_g) as usize > (max_depth - 1) * 4 {
            continue;
        }
        if seen.insert((sk.0, sk.1, sk.2, rem2, held2, q2)) {
            let sc = (rem2 as i32) * 100 + bo * 25 + ca * 2;
            frontier.push(SegNode {
                board: b2,
                rem_g: rem2,
                held: held2,
                q_pos: q2,
                spawn_cursor: sc2,
                spawned_total: sp,
                first_after_key: akey,
                first_after,
                path_board_keys: vec![sk],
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
                let sp = match spawn_cheese_exact(&mut b2, rem2, lines, spawn_holes, &mut sc2) {
                    Some(n) => n,
                    None => continue,
                };
                let sk = state_key(&b2, held2);
                let (bo, ca) = stack_metrics(&b2);
                if rem2 <= target_rem_g && bo <= max_bo && ca <= max_cells {
                    let mut pk = node.path_board_keys.clone();
                    pk.push(sk);
                    return Some(OptSol {
                        c_opt: depth,
                        spawned_total: node.spawned_total + sp,
                        first_after_key: node.first_after_key,
                        first_after: node.first_after.clone(),
                        path_keys: pk,
                    });
                }
                if rem2.saturating_sub(target_rem_g) as usize > rem_plies * 4 {
                    continue;
                }
                if seen.insert((sk.0, sk.1, sk.2, rem2, held2, q2)) {
                    let mut pk = node.path_board_keys.clone();
                    pk.push(sk);
                    let sc = (rem2 as i32) * 100 + bo * 25 + ca * 2;
                    next_frontier.push(SegNode {
                        board: b2,
                        rem_g: rem2,
                        held: held2,
                        q_pos: q2,
                        spawn_cursor: sc2,
                        spawned_total: node.spawned_total + sp,
                        first_after_key: node.first_after_key,
                        first_after: node.first_after.clone(),
                        path_board_keys: pk,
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

/// Replay Champion's Stage-2A BC-4 linear pre-filter (K=56) and internal beam (B=28)
/// along `a_opt`'s exact winning continuation `sol.path_keys[1..min(c_opt, 8)]`.
/// Returns `(survived_k56_all, survived_b28_bc4_all, first_drop_ply, worst_k56_rank)`.
fn check_internal_pruning(
    st: &StepState,
    sol: &OptSol,
    pieces: &[u8],
    spawn_holes: &[u8],
    sm: &SpatialValueModel,
    fst: &FastShapeTable,
    fgen: &mut FastPlaceGen,
) -> (bool, bool, usize, usize) {
    let mut b0 = sol.first_after.board_pre_spawn;
    let rem0 = sol.first_after.rem_g;
    let held0 = sol.first_after.held;
    let q0 = if st.held.is_none() && held0.is_some() {
        st.q_pos + 2
    } else {
        st.q_pos + 1
    };
    let mut sc0 = st.spawn_cursor;
    if spawn_cheese_exact(&mut b0, rem0, sol.first_after.lines, spawn_holes, &mut sc0).is_none() {
        return (false, false, 1, 999);
    }
    let max_check = sol.path_keys.len().min(8);
    if max_check <= 1 {
        return (true, true, 0, 1);
    }

    #[derive(Clone)]
    struct PNode {
        board: FastBoard,
        rem_g: u16,
        held: Option<u8>,
        q_pos: usize,
        spawn_cursor: usize,
        sk: ([u16; 16], u8, u8, Option<u8>),
    }

    let mut beam = vec![PNode {
        board: b0,
        rem_g: rem0,
        held: held0,
        q_pos: q0,
        spawn_cursor: sc0,
        sk: state_key(&b0, held0),
    }];
    let mut places: Vec<FastPlace> = Vec::with_capacity(96);
    let mut worst_k56_rank = 1usize;
    let mut survived_k56 = true;
    let mut survived_b28 = true;
    let mut first_drop_ply = 0usize;

    for ply_idx in 1..max_check {
        let target_sk = sol.path_keys[ply_idx];
        let mut children: Vec<(i64, PNode)> = Vec::new();
        let mut seen: HashSet<([u16; 16], u8, u8, Option<u8>)> = HashSet::new();
        for node in &beam {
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
                let (held2, q2) = if fp.did_hold {
                    if node.held.is_some() { (cur, node.q_pos + 1) } else { (cur, node.q_pos + 2) }
                } else {
                    (node.held, node.q_pos + 1)
                };
                let mut sc2 = node.spawn_cursor;
                if spawn_cheese_exact(&mut b2, rem2, lines, spawn_holes, &mut sc2).is_none() {
                    continue;
                }
                let sk = state_key(&b2, held2);
                if seen.insert(sk) {
                    // Exact Stage-2A BC-4 linear pre-filter!
                    let avail = held2.map_or(0u8, |h| 1u8 << h)
                        | (0..3)
                            .filter_map(|k| pieces.get(q2 + k).map(|&p| 1u8 << p))
                            .fold(0u8, |a, x| a | x);
                    let lin_sc = sm.evaluate_linear_board_with_bag_no_pe(&b2, rem2, held2, avail);
                    children.push((
                        lin_sc,
                        PNode {
                            board: b2,
                            rem_g: rem2,
                            held: held2,
                            q_pos: q2,
                            spawn_cursor: sc2,
                            sk,
                        },
                    ));
                }
            }
        }
        children.sort_unstable_by_key(|(sc, _)| *sc);
        let pos_k56 = children.iter().position(|(_, n)| n.sk == target_sk);
        match pos_k56 {
            Some(idx) => {
                let r1 = idx + 1;
                if r1 > worst_k56_rank {
                    worst_k56_rank = r1;
                }
                if r1 > 56 {
                    survived_k56 = false;
                    survived_b28 = false;
                    first_drop_ply = ply_idx + 1;
                    break;
                }
            }
            None => {
                survived_k56 = false;
                survived_b28 = false;
                first_drop_ply = ply_idx + 1;
                worst_k56_rank = 999;
                break;
            }
        }
        children.truncate(56);
        // Rerank top K=56 by full BC-4 MLP (proxy for B=28 truncation)
        let mut reranked: Vec<(i64, PNode)> = children
            .into_iter()
            .map(|(_, n)| {
                let avail = n.held.map_or(0u8, |h| 1u8 << h)
                    | (0..3)
                        .filter_map(|k| pieces.get(n.q_pos + k).map(|&p| 1u8 << p))
                        .fold(0u8, |a, x| a | x);
                let sc = sm.evaluate_board_with_bag(&n.board, n.rem_g, n.held, avail);
                (sc, n)
            })
            .collect();
        reranked.sort_unstable_by_key(|(sc, _)| *sc);
        let pos_b28 = reranked.iter().position(|(_, n)| n.sk == target_sk);
        if pos_b28.map_or(true, |idx| idx >= 28) {
            survived_b28 = false;
            first_drop_ply = ply_idx + 1;
            break;
        }
        reranked.truncate(28);
        beam = reranked.into_iter().map(|(_, n)| n).collect();
    }
    (survived_k56, survived_b28, first_drop_ply, worst_k56_rank)
}

struct InPimcCase {
    seed: u64,
    step: usize,
    rem_g: u16,
    c_ch: usize,
    c_opt: usize,
    spawned: usize,
    rank: usize,
    n_roots: usize,
    dv_8ply: f64,
    opt_ds: u8,
    st: StepState,
    sol: OptSol,
    surv_k56: bool,
    surv_b28: bool,
    drop_ply: usize,
    worst_k56_rank: usize,
}

fn main() {
    let t0 = Instant::now();
    let fst = FastShapeTable::new_srs();
    let mut fgen = FastPlaceGen::new();
    let sm = Arc::new(
        SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load spatial_bc4"),
    );

    let sv_map = load_bfsv_map("data/champ_sv_b02.bin");
    let raw = std::fs::read_to_string("data/champ_selfplay_b04.json").expect("read b04 json");
    let games: Vec<CompactGame> = serde_json::from_str(&raw).expect("parse json");

    let g_target: u16 = 4;
    let beam_w: usize = 512;
    let sample_stride: usize = 8;
    let m_worlds: usize = std::env::var("M_WORLDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);

    let mut cases: Vec<InPimcCase> = Vec::new();
    let mut zds_counter = 0usize;

    for g in &games {
        let states = replay_game(g, &fst);
        let pieces: Vec<u8> = g
            .pieces
            .chars()
            .map(|ch| color_to_idx(Color::try_from(ch).unwrap()) as u8)
            .collect();

        for t in 0..states.len() {
            let st = &states[t];
            if st.ds_cleared != 0 || st.rem_g < 20 || st.rem_g > 85 {
                continue;
            }
            zds_counter += 1;
            if zds_counter % sample_stride != 0 {
                continue;
            }
            let target_rem_g = st.rem_g - g_target;
            let t_end = match (t + 1..states.len()).find(|&k| states[k].rem_g <= target_rem_g) {
                Some(k) => k,
                None => continue,
            };
            let c_champ = t_end - t;
            if c_champ <= 3 || c_champ > 11 {
                continue;
            }
            let (bo_ch, ca_ch) = stack_metrics(&states[t_end].board);

            if let Some(sol) = solve_shorter_segment(
                st,
                target_rem_g,
                bo_ch,
                ca_ch + 2,
                &pieces,
                &g.spawn_holes,
                c_champ - 1,
                beam_w,
                &fst,
                &mut fgen,
            ) {
                let key = (g.id as u32, t as u16);
                if let Some(sv_list) = sv_map.get(&key) {
                    let v_ch = sv_list[0].v_search;
                    if let Some((rank, entry)) = sv_list
                        .iter()
                        .enumerate()
                        .find(|(_, e)| e.board_key == sol.first_after_key)
                    {
                        let (surv_k56, surv_b28, drop_ply, worst_k56_rank) = check_internal_pruning(
                            st,
                            &sol,
                            &pieces,
                            &g.spawn_holes,
                            &sm,
                            &fst,
                            &mut fgen,
                        );
                        cases.push(InPimcCase {
                            seed: g.id,
                            step: t,
                            rem_g: st.rem_g,
                            c_ch: c_champ,
                            c_opt: sol.c_opt,
                            spawned: sol.spawned_total,
                            rank: rank + 1,
                            n_roots: sv_list.len(),
                            dv_8ply: (entry.v_search - v_ch) as f64,
                            opt_ds: sol.first_after.ds,
                            st: st.clone(),
                            sol,
                            surv_k56,
                            surv_b28,
                            drop_ply,
                            worst_k56_rank,
                        });
                    }
                }
            }
        }
    }

    eprintln!(
        "Collected {} IN_PIMC midgame 0ds cases in {:.1}s. Running legal CRN full-rollouts (M={}, BC-4 W=12 MPR=3)...",
        cases.len(),
        t0.elapsed().as_secs_f64(),
        m_worlds
    );

    let mut cfg = BeamConfig::default();
    cfg.spatial_model = Some(sm);
    cfg.spatial_rerank_only = false;
    cfg.beam_width = 12;
    cfg.max_per_root = 3;
    cfg.rollout_horizon = 0;
    cfg.rollout_samples = 1;
    cfg.pimc_worlds = 0;
    cfg.root_pimc_worlds = 0;

    let total_tasks = cases.len() * m_worlds;
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(total_tasks.max(1));
    let next_task = std::sync::atomic::AtomicUsize::new(0);
    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    let log_step = (total_tasks / 8).max(1);

    // Pre-generate CRN worlds per case
    let mut worlds_p: Vec<Vec<Vec<u8>>> = Vec::with_capacity(cases.len());
    let mut worlds_h: Vec<Vec<Vec<u8>>> = Vec::with_capacity(cases.len());
    for c in &cases {
        let init_prev_hole = if c.st.board.garbage_rows > 0 {
            let h = (!c.st.board.data[0] & 0x3FF).trailing_zeros() as u8;
            if h < 10 { Some(h) } else { None }
        } else {
            None
        };
        let mut rng = 20261205u64
            .wrapping_add(c.seed.wrapping_mul(0x9E3779B97F4A7C15))
            .wrapping_add((c.step as u64).wrapping_mul(0xBF58476D1CE4E5B9));
        let mut wp = Vec::with_capacity(m_worlds);
        let mut wh = Vec::with_capacity(m_worlds);
        for _ in 0..m_worlds {
            wp.push(gen_crn_pieces(c.st.bag_mask, 360, &mut rng));
            wh.push(gen_crn_holes(init_prev_hole, 110, &mut rng));
        }
        worlds_p.push(wp);
        worlds_h.push(wh);
    }

    // (c_champ, top_ch, c_opt, top_opt)
    let mut res_grid: Vec<Vec<(f64, bool, f64, bool)>> =
        vec![vec![(0.0, false, 0.0, false); m_worlds]; cases.len()];

    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| {
                let mut ai = FastAI::new(cfg.clone());
                let fst_t = FastShapeTable::new_srs();
                let mut out = Vec::new();
                loop {
                    let ti = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ti >= total_tasks {
                        break;
                    }
                    let ci = ti / m_worlds;
                    let w = ti % m_worlds;
                    let c = &cases[ci];
                    let (c_ch, t_ch) = rollout_from_after(
                        &c.st.champ_after,
                        &worlds_p[ci][w],
                        &worlds_h[ci][w],
                        &mut ai,
                        &fst_t,
                    );
                    let (c_op, t_op) = rollout_from_after(
                        &c.sol.first_after,
                        &worlds_p[ci][w],
                        &worlds_h[ci][w],
                        &mut ai,
                        &fst_t,
                    );
                    let d = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if d == total_tasks || d % log_step == 0 {
                        let el = t0.elapsed().as_secs_f64();
                        let eta = el * (total_tasks - d) as f64 / d as f64;
                        eprintln!("  [CRN progress] {}/{} ({:.1}s, ETA {:.0}s)", d, total_tasks, el, eta);
                    }
                    out.push((ci, w, c_ch as f64, t_ch, c_op as f64, t_op));
                }
                out
            }));
        }
        for h in handles {
            for (ci, w, c_ch, t_ch, c_op, t_op) in h.join().unwrap() {
                res_grid[ci][w] = (c_ch, t_ch, c_op, t_op);
            }
        }
    });

    // Aggregate A/B/C breakdown!
    let mut n_clean = 0usize;
    let mut n_leg_vis = 0usize;
    let mut n_true_crn_win = 0usize;      // E_CRN[C_champ - C_opt] > 0
    let mut n_true_crn_sig = 0usize;      // E_CRN[C_champ - C_opt] > 1.5 * SE
    let mut n_hindsight_loss = 0usize;    // E_CRN[C_champ - C_opt] < 0
    let mut n_hindsight_sig = 0usize;     // E_CRN[C_champ - C_opt] < -1.5 * SE
    let mut dc_all_sum = 0.0f64;

    // Factor A vs C among ALL 32 cases and specifically among TRUE CRN-WIN cases
    let mut all_drop_k56 = 0usize;
    let mut all_drop_b28 = 0usize;
    let mut all_surv_both = 0usize;

    let mut true_drop_k56 = 0usize;
    let mut true_drop_b28 = 0usize;
    let mut true_surv_both = 0usize;

    println!("\n=== A/B/C Root-Cause Decomposition on {} IN_PIMC Midgame 0ds Cases ({:.1}s) ===", cases.len(), t0.elapsed().as_secs_f64());
    println!("  (dC_crn = E_CRN[C(a_champ) - C(a_opt)]: >0 means a_opt TRULY beats a_champ without hindsight!)\n");

    for (ci, c) in cases.iter().enumerate() {
        let tops: usize = res_grid[ci].iter().filter(|x| x.1 || x.3).count();
        let diffs: Vec<f64> = res_grid[ci].iter().map(|x| x.0 - x.2).collect();
        let m_f = m_worlds as f64;
        let dc_mean = diffs.iter().sum::<f64>() / m_f;
        let var = if m_worlds > 1 {
            diffs.iter().map(|&d| (d - dc_mean).powi(2)).sum::<f64>() / (m_f - 1.0)
        } else {
            0.0
        };
        let se = (var / m_f).sqrt();
        let leg_vis = c.c_opt <= 6 && c.spawned == 0;
        if leg_vis {
            n_leg_vis += 1;
        }
        if !c.surv_k56 {
            all_drop_k56 += 1;
        } else if !c.surv_b28 {
            all_drop_b28 += 1;
        } else {
            all_surv_both += 1;
        }

        if tops == 0 {
            n_clean += 1;
            dc_all_sum += dc_mean;
            if dc_mean > 1e-9 {
                n_true_crn_win += 1;
                if dc_mean > 1.5 * se {
                    n_true_crn_sig += 1;
                }
                if !c.surv_k56 {
                    true_drop_k56 += 1;
                } else if !c.surv_b28 {
                    true_drop_b28 += 1;
                } else {
                    true_surv_both += 1;
                }
            } else if dc_mean < -1e-9 {
                n_hindsight_loss += 1;
                if dc_mean < -1.5 * se {
                    n_hindsight_sig += 1;
                }
            }
        }
        let prune_tag = if !c.surv_k56 {
            format!("DROP_K56(ply{},r={})", c.drop_ply, c.worst_k56_rank)
        } else if !c.surv_b28 {
            format!("DROP_B28(ply{})", c.drop_ply)
        } else {
            format!("SURV_BOTH(max_k56_r={})", c.worst_k56_rank)
        };
        println!(
            "  #{:2} seed={} st={:3} rg={:2} | C:{:2}->{:2} sp={} vis={:5} | rk=#{}/{:2} dV={:+.2} | dC_crn={:+5.2} (SE={:4.2}) top={} | {}",
            ci + 1, c.seed, c.step, c.rem_g, c.c_ch, c.c_opt, c.spawned, leg_vis, c.rank, c.n_roots, c.dv_8ply, dc_mean, se, tops, prune_tag
        );
    }

    println!("\n--- Summary: Factor (B) Hindsight vs Legal CRN Expectation ---");
    println!("  Clean 0-topout cases: {}/{} | 100%-legally-visible (C_opt<=6 & sp==0): {}/{}", n_clean, cases.len(), n_leg_vis, cases.len());
    println!("  Mean dC_crn = E_CRN[C(a_champ) - C(a_opt)] = {:+.2} pcs (>0 means a_opt better)", dc_all_sum / n_clean.max(1) as f64);
    println!(
        "  a_opt TRUE CRN win (dC_crn > 0) : {:2}/{} ({:5.1}%) | sig (>1.5*SE) = {}",
        n_true_crn_win, n_clean, 100.0 * n_true_crn_win as f64 / n_clean.max(1) as f64, n_true_crn_sig
    );
    println!(
        "  Hindsight artifact (dC_crn < 0) : {:2}/{} ({:5.1}%) | sig (<-1.5*SE) = {}",
        n_hindsight_loss, n_clean, 100.0 * n_hindsight_loss as f64 / n_clean.max(1) as f64, n_hindsight_sig
    );

    println!("\n--- Summary: Factor (A) Internal Pruning vs Factor (C) Leaf Eval ---");
    println!("  [All {} IN_PIMC cases]:", cases.len());
    println!("    - (A1) Killed by Stage-2A BC-4 linear pre-filter (K=56): {:2} ({:5.1}%)", all_drop_k56, 100.0 * all_drop_k56 as f64 / cases.len().max(1) as f64);
    println!("    - (A2) Survived K=56, killed by B=28 BC-4 MLP beam     : {:2} ({:5.1}%)", all_drop_b28, 100.0 * all_drop_b28 as f64 / cases.len().max(1) as f64);
    println!("    - (C)  Survived BOTH K=56 & B=28 (Leaf Eval / CVaR)    : {:2} ({:5.1}%)", all_surv_both, 100.0 * all_surv_both as f64 / cases.len().max(1) as f64);
    println!("  [Strictly TRUE CRN-WIN {} cases (dC_crn > 0)]:", n_true_crn_win);
    println!("    - (A1) Killed by Stage-2A BC-4 linear pre-filter (K=56): {:2} ({:5.1}%)", true_drop_k56, 100.0 * true_drop_k56 as f64 / n_true_crn_win.max(1) as f64);
    println!("    - (A2) Survived K=56, killed by B=28 BC-4 MLP beam     : {:2} ({:5.1}%)", true_drop_b28, 100.0 * true_drop_b28 as f64 / n_true_crn_win.max(1) as f64);
    println!("    - (C)  Survived BOTH K=56 & B=28 (Leaf Eval / CVaR)    : {:2} ({:5.1}%)", true_surv_both, 100.0 * true_surv_both as f64 / n_true_crn_win.max(1) as f64);
}
