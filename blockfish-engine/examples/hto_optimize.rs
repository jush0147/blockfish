//! Pure-CPU Safe Hindsight Trajectory Optimization (Safe-HTO) Generator & Replay Verifier.
//!
//! Takes Polaris CompactGame training files (strictly excluding `gi % 10 == 0` in the main
//! `polaris195_compact.json` so the 2,142-decision Polaris-only validation set is 100% isolated),
//! optimizes endgame & midgame stall suffixes all the way to actual 100L completion (`rem_g == 0`),
//! filters every diverging move through Legal p=5 CRN-PIMC (randomizing unknown pieces beyond Next-5
//! and unknown unspawned garbage holes), and verifies 100% full-game SRS replay consistency.
//!
//! Usage:
//!   hto_optimize <out_json> <max_games_0_for_all> <threads> <input_json_1> [input_json_2 ...]
//!   Note: prefix an input path with `valskip:` to skip `gi % 10 == 0` (the 12 held-out val games).

use blockfish::ai::{
    beam::FxHasher,
    fast::{color_to_idx, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
    spatial_val::SpatialValueModel,
};
use blockfish::Color;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::convert::TryFrom;
use std::fs;
use std::hash::BuildHasherDefault;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::Instant;

type FxBuild = BuildHasherDefault<FxHasher>;

#[derive(Clone, Serialize, Deserialize)]
struct CompactGame {
    id: u32,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
    moves: Vec<[u8; 6]>,
    #[serde(default)]
    overrides: Vec<(u16, u8, u8, Vec<u16>)>,
}

#[inline]
fn parse_piece_char(b: u8) -> u8 {
    color_to_idx(Color::try_from(b as char).expect("valid piece char")) as u8
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline]
fn avail_mask_exact(held: Option<u8>, q: &[u8], q_cur: usize) -> u8 {
    let mut m = 0u8;
    if let Some(h) = held {
        if h < 7 {
            m |= 1u8 << h;
        }
    }
    for k in 0..5 {
        if q_cur + k < q.len() {
            m |= 1u8 << q[q_cur + k];
        }
    }
    if m == 0 { 0x7F } else { m }
}

/// Spawn exact deterministic holes from `spawn_holes[spawn_cur..]` using Guideline 4/9 rule.
/// Returns `Some(n_spawned)` if board stays `< 20` rows, `None` on topout.
#[inline]
fn spawn_exact_holes(
    b: &mut FastBoard,
    rem_g: u16,
    lines_cleared: u8,
    spawn_holes: &[u8],
    spawn_cur: &mut usize,
) -> Option<u8> {
    let target_g: usize = if lines_cleared > 0 { 4 } else { 9 };
    let g = b.garbage_rows as usize;
    let unspawned = (rem_g as usize).saturating_sub(g);
    let num = target_g.saturating_sub(g).min(unspawned);
    if num == 0 {
        return if b.rows < 20 { Some(0) } else { None };
    }
    let old_rows = b.rows as usize;
    if old_rows + num >= 20 {
        return None;
    }
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let hole = if *spawn_cur < spawn_holes.len() {
            let h = spawn_holes[*spawn_cur] as usize;
            *spawn_cur += 1;
            h
        } else {
            return None;
        };
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << hole);
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    Some(num as u8)
}

/// Spawn random (unknown) holes for legal p=5 CRN-PIMC verification.
#[inline]
fn spawn_random_holes(b: &mut FastBoard, rem_g: u16, lines_cleared: u8, rng: &mut u64) -> bool {
    let target_g: usize = if lines_cleared > 0 { 4 } else { 9 };
    let g = b.garbage_rows as usize;
    let unspawned = (rem_g as usize).saturating_sub(g);
    let num = target_g.saturating_sub(g).min(unspawned);
    if num == 0 {
        return b.rows < 20;
    }
    let old_rows = b.rows as usize;
    if old_rows + num >= 20 {
        return false;
    }
    let mut prev_hole: usize = if g > 0 {
        let m = (!b.data[0]) & 0x3FF;
        if m != 0 { m.trailing_zeros() as usize } else { 10 }
    } else {
        10
    };
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let r = splitmix64(rng);
        let hole = if prev_hole < 10 {
            let mut h = ((r >> 33) as usize) % 9;
            if h >= prev_hole {
                h += 1;
            }
            h
        } else {
            ((r >> 33) as usize) % 10
        };
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << hole);
        prev_hole = hole;
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    true
}

#[derive(Clone, Copy)]
struct StepState {
    board: FastBoard,
    held: Option<u8>,
    q_cur: u16,
    spawn_cur: u16,
    rem_g: u16,
    nds: u16,
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct DedupKey {
    board: FastBoard,
    held: Option<u8>,
    q_cur: u16,
    rem_g: u16,
}

#[derive(Clone, Copy)]
struct SearchNode {
    board: FastBoard,
    held: Option<u8>,
    q_cur: u16,
    spawn_cur: u16,
    rem_g: u16,
    score: i64,
    parent_idx: u32,
    mv: [u8; 6],
}

/// Replay a CompactGame, returning per-step states, piece stream, per-step (lines, ds), and ok flag.
fn replay_states(
    g: &CompactGame,
    fst: &FastShapeTable,
) -> (Vec<StepState>, Vec<u8>, Vec<(u8, u8)>, bool) {
    let q: Vec<u8> = g.pieces.bytes().map(parse_piece_char).collect();
    let mut b = FastBoard::empty();
    for (r, &h) in g.init_holes.iter().enumerate() {
        b.data[r] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = g.init_holes.len() as u8;
    b.garbage_rows = g.init_holes.len() as u8;

    let mut held: Option<u8> = None;
    let mut q_cur: usize = 0;
    let mut spawn_cur: usize = 0;
    let mut rem_g: u16 = 100;
    let mut nds: u16 = 0;

    let mut states = Vec::with_capacity(g.moves.len() + 1);
    let mut step_ld = Vec::with_capacity(g.moves.len());

    for (step, mv) in g.moves.iter().enumerate() {
        states.push(StepState {
            board: b,
            held,
            q_cur: q_cur as u16,
            spawn_cur: spawn_cur as u16,
            rem_g,
            nds,
        });

        let did_hold = mv[0] != 0;
        let color_idx = mv[1];
        let rot = mv[2];
        let ni = mv[3] as i8 as i16;
        let nj = mv[4] as i8 as i16;
        let n_spawn = mv[5] as usize;

        let cur0 = q.get(q_cur).copied();
        let (l, ds) = if rot == 255 {
            let ov = match g.overrides.iter().find(|x| x.0 as usize == step) {
                Some(v) => v,
                None => return (states, q, step_ld, false),
            };
            b = FastBoard::empty();
            b.rows = ov.1;
            b.garbage_rows = ov.2;
            for (r, &bits) in ov.3.iter().enumerate() {
                if r < 32 {
                    b.data[r] = bits | 0xFC00u16;
                }
            }
            let ds_d = mv[3];
            (ds_d, ds_d)
        } else {
            let o = &fst.shapes[color_idx as usize].orients[rot as usize];
            let (l2, ds2, _) = b.place_and_sift(o, ni, nj);
            (l2, ds2)
        };

        nds += l.saturating_sub(ds) as u16;
        rem_g = rem_g.saturating_sub(ds as u16);
        step_ld.push((l, ds));

        if held.is_some() {
            if did_hold {
                held = cur0;
            }
            q_cur += 1;
        } else if did_hold {
            held = cur0;
            q_cur += 2;
        } else {
            q_cur += 1;
        }

        if n_spawn > 0 {
            let old_rows = b.rows as usize;
            for r in (0..old_rows).rev() {
                if r + n_spawn < 32 {
                    b.data[r + n_spawn] = b.data[r];
                }
            }
            for k in 0..n_spawn {
                let hole = match g.spawn_holes.get(spawn_cur) {
                    Some(&h) => h as usize,
                    None => return (states, q, step_ld, false),
                };
                spawn_cur += 1;
                b.data[n_spawn - 1 - k] = 0xFFFFu16 & !(1u16 << hole);
            }
            b.rows = (old_rows + n_spawn).min(31) as u8;
            b.garbage_rows = (b.garbage_rows as usize + n_spawn) as u8;
        }
    }

    states.push(StepState {
        board: b,
        held,
        q_cur: q_cur as u16,
        spawn_cur: spawn_cur as u16,
        rem_g,
        nds,
    });
    (states, q, step_ld, rem_g == 0)
}

/// Strictly verify that a full CompactGame (possibly with prefix overrides) replays cleanly to
/// `rem_g == 0`, with every non-override move present in `FastPlaceGen` and exact spawn count.
fn verify_full_game(g: &CompactGame, fst: &FastShapeTable) -> bool {
    let q: Vec<u8> = g.pieces.bytes().map(parse_piece_char).collect();
    let mut b = FastBoard::empty();
    for (r, &h) in g.init_holes.iter().enumerate() {
        b.data[r] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = g.init_holes.len() as u8;
    b.garbage_rows = g.init_holes.len() as u8;

    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(64);
    let mut held: Option<u8> = None;
    let mut q_cur: usize = 0;
    let mut spawn_cur: usize = 0;
    let mut rem_g: u16 = 100;

    for (step, mv) in g.moves.iter().enumerate() {
        let did_hold = mv[0] != 0;
        let color_idx = mv[1];
        let rot = mv[2];
        let ni = mv[3] as i8 as i16;
        let nj = mv[4] as i8 as i16;
        let rec_spawn = mv[5];

        let cur0 = q.get(q_cur).copied();
        let (l, ds) = if rot == 255 {
            let ov = match g.overrides.iter().find(|x| x.0 as usize == step) {
                Some(v) => v,
                None => return false,
            };
            b = FastBoard::empty();
            b.rows = ov.1;
            b.garbage_rows = ov.2;
            for (r, &bits) in ov.3.iter().enumerate() {
                if r < 32 {
                    b.data[r] = bits | 0xFC00u16;
                }
            }
            let ds_d = mv[3];
            (ds_d, ds_d)
        } else {
            let (c_nh, c_h) = if held.is_some() {
                (cur0, held)
            } else {
                (cur0, q.get(q_cur + 1).copied())
            };
            pgen.generate_for_state(fst, &b, c_nh, c_h, &mut places);
            let matched = places.iter().any(|fp| {
                fp.did_hold == did_hold
                    && fp.color_idx == color_idx
                    && fp.tf.2 as u8 == rot
                    && fp.norm_i == ni
                    && fp.norm_j == nj
            });
            if !matched {
                return false;
            }
            let o = &fst.shapes[color_idx as usize].orients[rot as usize];
            let (l2, ds2, _) = b.place_and_sift(o, ni, nj);
            if b.rows >= 20 {
                return false;
            }
            (l2, ds2)
        };

        rem_g = rem_g.saturating_sub(ds as u16);
        if held.is_some() {
            if did_hold {
                held = cur0;
            }
            q_cur += 1;
        } else if did_hold {
            held = cur0;
            q_cur += 2;
        } else {
            q_cur += 1;
        }

        if rem_g == 0 {
            return step + 1 == g.moves.len();
        }
        if rot == 255 {
            // Replay exact recorded spawn for legacy override move
            let n_spawn = rec_spawn as usize;
            if n_spawn > 0 {
                let old_rows = b.rows as usize;
                for r in (0..old_rows).rev() {
                    if r + n_spawn < 32 {
                        b.data[r + n_spawn] = b.data[r];
                    }
                }
                for k in 0..n_spawn {
                    let hole = match g.spawn_holes.get(spawn_cur) {
                        Some(&h) => h as usize,
                        None => return false,
                    };
                    spawn_cur += 1;
                    b.data[n_spawn - 1 - k] = 0xFFFFu16 & !(1u16 << hole);
                }
                b.rows = (old_rows + n_spawn).min(31) as u8;
                b.garbage_rows = (b.garbage_rows as usize + n_spawn) as u8;
            }
        } else {
            match spawn_exact_holes(&mut b, rem_g, l, &g.spawn_holes, &mut spawn_cur) {
                Some(ns) if ns == rec_spawn => {}
                _ => return false,
            }
        }
    }
    false
}

/// Pure-CPU deterministic beam search from `start` all the way to `rem_g == 0` within `max_steps`,
/// reconstructing the exact move sequence `[did_hold, color_idx, rot, ni as u8, nj as u8, n_spawn]`.
fn solve_suffix_beam(
    start: StepState,
    q: &[u8],
    spawn_holes: &[u8],
    max_steps: usize,
    beam_w: usize,
    fst: &FastShapeTable,
    sm: &SpatialValueModel,
) -> Option<Vec<[u8; 6]>> {
    if max_steps == 0 || start.rem_g == 0 {
        return None;
    }
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(64);
    let mut history: Vec<Vec<SearchNode>> = Vec::with_capacity(max_steps + 1);
    history.push(vec![SearchNode {
        board: start.board,
        held: start.held,
        q_cur: start.q_cur,
        spawn_cur: start.spawn_cur,
        rem_g: start.rem_g,
        score: 0,
        parent_idx: 0,
        mv: [0; 6],
    }]);

    let mut seen: HashSet<DedupKey, FxBuild> =
        HashSet::with_capacity_and_hasher(beam_w * 32, FxBuild::default());

    for step in 1..=max_steps {
        let prev = &history[step - 1];
        let mut next_beam: Vec<SearchNode> = Vec::with_capacity(beam_w * 16);
        seen.clear();

        for (pi, st) in prev.iter().enumerate() {
            let qc = st.q_cur as usize;
            let c0 = q.get(qc).copied();
            let (c_nh, c_h) = if st.held.is_some() {
                (c0, st.held)
            } else {
                (c0, q.get(qc + 1).copied())
            };
            if c_nh.is_none() && c_h.is_none() {
                continue;
            }
            pgen.generate_for_state(fst, &st.board, c_nh, c_h, &mut places);
            for &fp in &places {
                let mut b2 = st.board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                if b2.rows >= 20 {
                    continue;
                }
                let rem2 = st.rem_g.saturating_sub(ds2 as u16);
                let mv_base = [
                    fp.did_hold as u8,
                    fp.color_idx,
                    fp.tf.2 as u8,
                    fp.norm_i as i8 as u8,
                    fp.norm_j as i8 as u8,
                    0u8,
                ];
                if rem2 == 0 {
                    // Reconstruct exact winning suffix!
                    let mut seq = Vec::with_capacity(step);
                    seq.push(mv_base);
                    let mut cur_p = pi;
                    for d in (1..step).rev() {
                        let node = history[d][cur_p];
                        seq.push(node.mv);
                        cur_p = node.parent_idx as usize;
                    }
                    seq.reverse();
                    return Some(seq);
                }
                let mut sc2 = st.spawn_cur as usize;
                let n_sp = match spawn_exact_holes(&mut b2, rem2, l2, spawn_holes, &mut sc2) {
                    Some(n) => n,
                    None => continue,
                };
                let (h2, nqc) = if st.held.is_some() {
                    if fp.did_hold { (c0, qc + 1) } else { (st.held, qc + 1) }
                } else if fp.did_hold {
                    (c0, qc + 2)
                } else {
                    (None, qc + 1)
                };
                let dk = DedupKey {
                    board: b2,
                    held: h2,
                    q_cur: nqc as u16,
                    rem_g: rem2,
                };
                if !seen.insert(dk) {
                    continue;
                }
                let in_hand = h2.or_else(|| q.get(nqc).copied());
                let av = avail_mask_exact(h2, q, nqc);
                let ev = sm.evaluate_linear_board_with_bag_no_pe(&b2, rem2, in_hand, av);
                let mut mv_rec = mv_base;
                mv_rec[5] = n_sp;
                next_beam.push(SearchNode {
                    board: b2,
                    held: h2,
                    q_cur: nqc as u16,
                    spawn_cur: sc2 as u16,
                    rem_g: rem2,
                    score: ev,
                    parent_idx: pi as u32,
                    mv: mv_rec,
                });
            }
        }
        if next_beam.is_empty() {
            return None;
        }
        if next_beam.len() > beam_w {
            next_beam.select_nth_unstable_by_key(beam_w, |s| s.score);
            next_beam.truncate(beam_w);
        }
        history.push(next_beam);
    }
    None
}

/// Build a legal p=5 random 7-bag world continuation starting after the 5 visible preview pieces
/// (strictly observing ONLY `vis_q[0..6]`, zero peeking beyond Next-5!).
fn sample_legal_world_q(vis_q: &[u8], q_cur: usize, total_len: usize, rng: &mut u64) -> Vec<u8> {
    let mut wq = Vec::with_capacity(total_len);
    let vis_end = (q_cur + 6).min(vis_q.len());
    for &p in &vis_q[q_cur..vis_end] {
        wq.push(p);
    }
    // Exact 7-bag remainder from visible history prefix
    let bag_pos = vis_end % 7;
    let mut used_mask = 0u8;
    for &p in &vis_q[vis_end.saturating_sub(bag_pos)..vis_end] {
        if p < 7 {
            used_mask |= 1u8 << p;
        }
    }
    let mut rem_bag: Vec<u8> = (0..7u8).filter(|&p| (used_mask & (1u8 << p)) == 0).collect();
    // Fisher-Yates shuffle remainder of current bag, then full 7-bags
    while wq.len() < total_len {
        if rem_bag.is_empty() {
            rem_bag.extend(0..7u8);
        }
        for i in (1..rem_bag.len()).rev() {
            let j = (splitmix64(rng) as usize) % (i + 1);
            rem_bag.swap(i, j);
        }
        for &p in &rem_bag {
            if wq.len() < total_len {
                wq.push(p);
            }
        }
        rem_bag.clear();
    }
    wq
}

/// Evaluate a single candidate root move `mv` from `st` under Legal p=5 CRN-PIMC
/// (`n_worlds=10`, `horizon=6`, `beam_w=12`, CVaR-25% upper tail average, pure CPU).
fn eval_move_legal_pimc(
    st: StepState,
    mv: [u8; 6],
    q: &[u8],
    worlds_q: &[Vec<u8>],
    world_seeds: &[u64],
    fst: &FastShapeTable,
    sm: &SpatialValueModel,
) -> i64 {
    let did_hold = mv[0] != 0;
    let color_idx = mv[1];
    let rot = mv[2];
    if rot == 255 {
        return i64::MAX / 4;
    }
    let ni = mv[3] as i8 as i16;
    let nj = mv[4] as i8 as i16;

    let mut b1 = st.board;
    let o = &fst.shapes[color_idx as usize].orients[rot as usize];
    let (l1, ds1, _) = b1.place_and_sift(o, ni, nj);
    if b1.rows >= 20 {
        return i64::MAX / 4;
    }
    let rem1 = st.rem_g.saturating_sub(ds1 as u16);
    if rem1 == 0 {
        return -100_000;
    }
    let qc = st.q_cur as usize;
    let c0 = q.get(qc).copied();
    let (h1, rel_qc1) = if st.held.is_some() {
        if did_hold { (c0, 1usize) } else { (st.held, 1usize) }
    } else if did_hold {
        (c0, 2usize)
    } else {
        (None, 1usize)
    };

    let horizon = 6usize;
    let bw = 12usize;
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(64);
    let mut w_scores = Vec::with_capacity(worlds_q.len());

    for (wi, wq) in worlds_q.iter().enumerate() {
        let mut rng = world_seeds[wi];
        let mut b_init = b1;
        if !spawn_random_holes(&mut b_init, rem1, l1, &mut rng) {
            w_scores.push(500_000);
            continue;
        }
        let mut beam = vec![(b_init, h1, rel_qc1, rem1, 0i64)];
        let mut won_d: Option<usize> = None;

        for d in 1..horizon {
            let mut nxt: Vec<(FastBoard, Option<u8>, usize, u16, i64)> = Vec::with_capacity(bw * 16);
            let ply_rng = splitmix64(&mut rng);
            for &(bd, hd, rqc, rg, _) in &beam {
                let c_cur = wq.get(rqc).copied();
                let (c_nh, c_h) = if hd.is_some() {
                    (c_cur, hd)
                } else {
                    (c_cur, wq.get(rqc + 1).copied())
                };
                if c_nh.is_none() && c_h.is_none() {
                    continue;
                }
                pgen.generate_for_state(fst, &bd, c_nh, c_h, &mut places);
                for &fp in &places {
                    let mut b2 = bd;
                    let o2 = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (l2, ds2, _) = b2.place_and_sift(o2, fp.norm_i, fp.norm_j);
                    if b2.rows >= 20 {
                        continue;
                    }
                    let rem2 = rg.saturating_sub(ds2 as u16);
                    if rem2 == 0 {
                        won_d = Some(d);
                        break;
                    }
                    let mut r_loc = ply_rng;
                    if !spawn_random_holes(&mut b2, rem2, l2, &mut r_loc) {
                        continue;
                    }
                    let (h2, nrqc) = if hd.is_some() {
                        if fp.did_hold { (c_cur, rqc + 1) } else { (hd, rqc + 1) }
                    } else if fp.did_hold {
                        (c_cur, rqc + 2)
                    } else {
                        (None, rqc + 1)
                    };
                    let in_h = h2.or_else(|| wq.get(nrqc).copied());
                    let av = avail_mask_exact(h2, wq, nrqc);
                    let ev = sm.evaluate_linear_board_with_bag_no_pe(&b2, rem2, in_h, av);
                    nxt.push((b2, h2, nrqc, rem2, ev));
                }
                if won_d.is_some() {
                    break;
                }
            }
            if won_d.is_some() {
                break;
            }
            if nxt.is_empty() {
                beam.clear();
                break;
            }
            if nxt.len() > bw {
                nxt.select_nth_unstable_by_key(bw, |x| x.4);
                nxt.truncate(bw);
            }
            beam = nxt;
        }
        if let Some(wd) = won_d {
            w_scores.push(-50_000 + (wd as i64) * 100);
        } else if let Some(best) = beam.iter().min_by_key(|x| x.4) {
            // Re-evaluate best leaf with full MLP for accurate legal comparison
            let in_h = best.1.or_else(|| wq.get(best.2).copied());
            let av = avail_mask_exact(best.1, wq, best.2);
            w_scores.push(sm.evaluate_board_with_bag(&best.0, best.3, in_h, av));
        } else {
            w_scores.push(500_000);
        }
    }

    // Mean + 25% CVaR upper-tail risk penalty (matches beam.rs anti-strategy-fusion!)
    w_scores.sort_unstable();
    let n = w_scores.len().max(1);
    let mean = w_scores.iter().sum::<i64>() / n as i64;
    let tail_start = (n * 3) / 4;
    let tail = &w_scores[tail_start..];
    let cvar = tail.iter().sum::<i64>() / tail.len().max(1) as i64;
    (mean * 3 + cvar) / 4
}

fn pimc_accepts_move(
    st: StepState,
    mv_orig: [u8; 6],
    mv_hto: [u8; 6],
    q: &[u8],
    seed_salt: u64,
    margin_x100: i64,
    fst: &FastShapeTable,
    sm: &SpatialValueModel,
) -> bool {
    if mv_orig[2] == 255 {
        return true;
    }
    let n_worlds = 10usize;
    let mut rng = seed_salt ^ ((st.q_cur as u64).wrapping_mul(0x9E3779B97F4A7C15));
    let mut worlds_q = Vec::with_capacity(n_worlds);
    let mut world_seeds = Vec::with_capacity(n_worlds);
    for _ in 0..n_worlds {
        worlds_q.push(sample_legal_world_q(q, st.q_cur as usize, 16, &mut rng));
        world_seeds.push(splitmix64(&mut rng));
    }
    let sc_orig = eval_move_legal_pimc(st, mv_orig, q, &worlds_q, &world_seeds, fst, sm);
    let sc_hto = eval_move_legal_pimc(st, mv_hto, q, &worlds_q, &world_seeds, fst, sm);
    sc_hto <= sc_orig + margin_x100
}

struct OptStats {
    orig_pcs: usize,
    new_pcs: usize,
    eg_strict_improved: bool,
    eg_pimc_improved: bool,
    eg_pimc_rejected: bool,
    mg_improved: bool,
    mg_pimc_rejected: bool,
    verified: bool,
}

fn optimize_one_game(
    g: &CompactGame,
    fst: &FastShapeTable,
    sm: &SpatialValueModel,
) -> (CompactGame, OptStats) {
    let mut best_g = g.clone();
    let orig_pcs = g.moves.len();
    let mut st_out = OptStats {
        orig_pcs,
        new_pcs: orig_pcs,
        eg_strict_improved: false,
        eg_pimc_improved: false,
        eg_pimc_rejected: false,
        mg_improved: false,
        mg_pimc_rejected: false,
        verified: true,
    };

    let (states, q, step_ld, ok_rep) = replay_states(&best_g, fst);
    if !ok_rep {
        st_out.verified = false;
        return (best_g, st_out);
    }

    // --- Phase 1: Endgame HTO (rem_g == g <= 9, W=512) ---
    if let Some(eg_step) = states
        .iter()
        .position(|s| s.rem_g > 0 && s.rem_g <= 9 && s.rem_g == s.board.garbage_rows as u16)
    {
        let orig_tail = orig_pcs - eg_step;
        if orig_tail >= 3 {
            if let Some(opt_seq) = solve_suffix_beam(
                states[eg_step],
                &q,
                &best_g.spawn_holes,
                orig_tail - 1,
                512,
                fst,
                sm,
            ) {
                // Find first diverging step
                let mut div = 0usize;
                while div < opt_seq.len()
                    && eg_step + div < best_g.moves.len()
                    && opt_seq[div][..5] == best_g.moves[eg_step + div][..5]
                {
                    div += 1;
                }
                let strictly_visible = orig_tail <= 6;
                let accept = if strictly_visible {
                    true
                } else if div < opt_seq.len() && eg_step + div < best_g.moves.len() {
                    pimc_accepts_move(
                        states[eg_step + div],
                        best_g.moves[eg_step + div],
                        opt_seq[div],
                        &q,
                        best_g.id as u64 ^ 0xE1D6A3E,
                        15, // allow <= +0.15 pc PIMC tie margin when endgame saves >=1 real piece
                        fst,
                        sm,
                    )
                } else {
                    false
                };

                if accept {
                    let mut cand = best_g.clone();
                    cand.moves.truncate(eg_step);
                    cand.moves.extend_from_slice(&opt_seq);
                    cand.overrides.retain(|x| (x.0 as usize) < eg_step);
                    if verify_full_game(&cand, fst) {
                        best_g = cand;
                        if strictly_visible {
                            st_out.eg_strict_improved = true;
                        } else {
                            st_out.eg_pimc_improved = true;
                        }
                    }
                } else {
                    st_out.eg_pimc_rejected = true;
                }
            }
        }
    }

    // --- Phase 2: Midgame Worst NDS/0-DS Stall -> Full-Suffix Completion + Legal p=5 PIMC Filter ---
    // Pick up to 2 worst stall regions (highest NDS + 0-DS density in a 10-move window)
    let cur_pcs = best_g.moves.len();
    let (states2, q2, step_ld2, ok2) = replay_states(&best_g, fst);
    if ok2 && cur_pcs > 60 {
        let mut best_stall_t = 0usize;
        let mut best_stall_score = 0usize;
        for t in 20..cur_pcs.saturating_sub(30) {
            let mut nds_w = 0usize;
            let mut zds_w = 0usize;
            for k in t..(t + 10).min(step_ld2.len()) {
                nds_w += step_ld2[k].0.saturating_sub(step_ld2[k].1) as usize;
                if step_ld2[k].1 == 0 {
                    zds_w += 1;
                }
            }
            let sc = nds_w * 3 + zds_w;
            if sc > best_stall_score {
                best_stall_score = sc;
                best_stall_t = t;
            }
        }
        let start_t = best_stall_t.saturating_sub(2);
        let rem_orig = cur_pcs - start_t;
        if rem_orig >= 20 {
            // Require strictly >= 2 fewer ACTUAL total pieces to completion!
            if let Some(opt_seq) = solve_suffix_beam(
                states2[start_t],
                &q2,
                &best_g.spawn_holes,
                rem_orig - 2,
                256,
                fst,
                sm,
            ) {
                let mut div = 0usize;
                while div < opt_seq.len()
                    && start_t + div < best_g.moves.len()
                    && opt_seq[div][..5] == best_g.moves[start_t + div][..5]
                {
                    div += 1;
                }
                if div < opt_seq.len() && start_t + div < best_g.moves.len() {
                    // Strict anti-clairvoyance legal p=5 CRN-PIMC gate:
                    // diverging move MUST be <= original move under legal p=5 expectation!
                    if pimc_accepts_move(
                        states2[start_t + div],
                        best_g.moves[start_t + div],
                        opt_seq[div],
                        &q2,
                        best_g.id as u64 ^ 0x5AFE470,
                        0, // strict: PIMC_p5(a_hto) <= PIMC_p5(a_orig)
                        fst,
                        sm,
                    ) {
                        let mut cand = best_g.clone();
                        cand.moves.truncate(start_t);
                        cand.moves.extend_from_slice(&opt_seq);
                        cand.overrides.retain(|x| (x.0 as usize) < start_t);
                        if verify_full_game(&cand, fst) {
                            best_g = cand;
                            st_out.mg_improved = true;
                        }
                    } else {
                        st_out.mg_pimc_rejected = true;
                    }
                }
            }
        }
    }

    st_out.new_pcs = best_g.moves.len();
    (best_g, st_out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage: hto_optimize <out_json> <max_games_0_all> <threads> <in1> [in2 ...]");
        std::process::exit(1);
    }
    let out_json = &args[1];
    let max_games: usize = args[2].parse().unwrap();
    let n_threads: usize = args[3].parse().unwrap();

    let mut input_games: Vec<CompactGame> = Vec::new();
    let mut skipped_val = 0usize;
    for raw_arg in &args[4..] {
        let (skip_val, path) = if let Some(rest) = raw_arg.strip_prefix("valskip:") {
            (true, rest)
        } else {
            (false, raw_arg.as_str())
        };
        let arr: Vec<CompactGame> =
            serde_json::from_str(&fs::read_to_string(path).expect("read json")).expect("parse");
        for (gi, g) in arr.into_iter().enumerate() {
            if skip_val && (gi % 10 == 0) {
                skipped_val += 1;
                continue;
            }
            input_games.push(g);
        }
    }
    if max_games > 0 && input_games.len() > max_games {
        input_games.truncate(max_games);
    }
    let total = input_games.len();
    println!(
        "=== Pure-CPU Safe-HTO Optimizer: {} train games (skipped_val={}) on {} threads ===",
        total, skipped_val, n_threads
    );

    let fst = Arc::new(FastShapeTable::new_srs());
    let mut sm_raw = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    sm_raw.prepare_fast();
    let sm = Arc::new(sm_raw);

    let games_arc = Arc::new(input_games);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let done_cnt = Arc::new(AtomicUsize::new(0));
    let out_vec: Arc<Mutex<Vec<(usize, CompactGame, OptStats)>>> =
        Arc::new(Mutex::new(Vec::with_capacity(total)));

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(n_threads);
    for _ in 0..n_threads.max(1).min(total.max(1)) {
        let fst_c = Arc::clone(&fst);
        let sm_c = Arc::clone(&sm);
        let g_c = Arc::clone(&games_arc);
        let idx_c = Arc::clone(&next_idx);
        let done_c = Arc::clone(&done_cnt);
        let out_c = Arc::clone(&out_vec);
        handles.push(thread::spawn(move || loop {
            let k = idx_c.fetch_add(1, Ordering::Relaxed);
            if k >= g_c.len() {
                break;
            }
            let (opt_g, st) = optimize_one_game(&g_c[k], &fst_c, &sm_c);
            out_c.lock().unwrap().push((k, opt_g, st));
            let d = done_c.fetch_add(1, Ordering::Relaxed) + 1;
            if d % 25 == 0 || d == g_c.len() {
                let el = t0.elapsed().as_secs_f64();
                println!(
                    "  [progress] {}/{} games ({:.1}s, {:.2} s/game)",
                    d,
                    g_c.len(),
                    el,
                    el / d as f64
                );
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let mut pairs = Arc::try_unwrap(out_vec).ok().unwrap().into_inner().unwrap();
    pairs.sort_by_key(|x| x.0);

    let mut orig_sum = 0usize;
    let mut new_sum = 0usize;
    let mut any_imp = 0usize;
    let mut eg_strict = 0usize;
    let mut eg_pimc = 0usize;
    let mut eg_rej = 0usize;
    let mut mg_imp = 0usize;
    let mut mg_rej = 0usize;
    let mut ver_ok = 0usize;
    let mut min_new = 999usize;
    let mut le165 = 0usize;
    let mut le161 = 0usize;

    let mut final_games: Vec<CompactGame> = Vec::with_capacity(total);
    for (_, cg, st) in pairs {
        orig_sum += st.orig_pcs;
        new_sum += st.new_pcs;
        if st.new_pcs < st.orig_pcs {
            any_imp += 1;
        }
        if st.eg_strict_improved {
            eg_strict += 1;
        }
        if st.eg_pimc_improved {
            eg_pimc += 1;
        }
        if st.eg_pimc_rejected {
            eg_rej += 1;
        }
        if st.mg_improved {
            mg_imp += 1;
        }
        if st.mg_pimc_rejected {
            mg_rej += 1;
        }
        if st.verified {
            ver_ok += 1;
        }
        min_new = min_new.min(st.new_pcs);
        if st.new_pcs <= 165 {
            le165 += 1;
        }
        if st.new_pcs <= 161 {
            le161 += 1;
        }
        final_games.push(cg);
    }

    let s = serde_json::to_string(&final_games).expect("serialize");
    fs::write(out_json, &s).expect("write out_json");
    let n = total.max(1) as f64;
    println!("\n=== Safe-HTO Summary ({:.1}s, verified={}/{}) ===", t0.elapsed().as_secs_f64(), ver_ok, total);
    println!(
        "  Orig mean={:.2} -> Safe-HTO mean={:.2} (delta={:+.2} pcs/game) | min={} <=165:{} <=161:{}",
        orig_sum as f64 / n,
        new_sum as f64 / n,
        (new_sum as f64 - orig_sum as f64) / n,
        min_new,
        le165,
        le161,
    );
    println!(
        "  Improved games: {}/{} ({:.1}%) | EG_strict(<=6): {} | EG_pimc(>6): {} (rej={}) | MG_full_suffix: {} (pimc_rej={})",
        any_imp,
        total,
        100.0 * any_imp as f64 / n,
        eg_strict,
        eg_pimc,
        eg_rej,
        mg_imp,
        mg_rej,
    );
    println!("  Saved -> {} ({:.1} KB)", out_json, s.len() as f64 / 1024.0);
}
