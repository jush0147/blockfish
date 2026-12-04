//! Pure-CPU Hindsight Trajectory Optimization (HTO) Feasibility & Cost Benchmark.
//!
//! Strictly uses ONLY training Polaris games (`gi % 10 != 0` in `polaris195_compact.json`),
//! keeping the 12 validation games (`gi % 10 == 0`, 2,142 decisions) 100% isolated.
//!
//! Benchmarks 3 pure-CPU HTO regimes on Polaris's exact deterministic piece & garbage streams:
//!   1. Endgame Exact-Info HTO (from first step where `rem_g == g <= 9`, 100% visible garbage!)
//!   2. Midgame Local-Window HTO (10-ply backtrack around NDS / 0-DS turns)
//!   3. Full-Game Omniscient Beam HTO (W=128 & W=512 using BC-4 SpatialValueModel)

use blockfish::ai::{
    beam::FxHasher,
    fast::{color_to_idx, FastBoard, FastPlaceGen, FastShapeTable},
    spatial_val::SpatialValueModel,
};
use blockfish::Color;
use serde::Deserialize;
use std::collections::HashSet;
use std::convert::TryFrom;
use std::fs;
use std::hash::BuildHasherDefault;
use std::time::Instant;

type FxBuild = BuildHasherDefault<FxHasher>;

#[derive(Deserialize)]
struct CompactGame {
    id: u32,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
    moves: Vec<[u8; 6]>,
    #[serde(default)]
    overrides: Vec<(u16, u8, u8, Vec<u16>)>,
}

fn parse_piece_char(b: u8) -> u8 {
    let c = Color::try_from(b as char).expect("valid piece char");
    color_to_idx(c) as u8
}

#[inline]
fn spawn_exact_holes(
    b: &mut FastBoard,
    rem_g: u16,
    lines_cleared: u8,
    spawn_holes: &[u8],
    spawn_cur: &mut usize,
) -> bool {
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
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let hole = if *spawn_cur < spawn_holes.len() {
            let h = spawn_holes[*spawn_cur] as usize;
            *spawn_cur += 1;
            h
        } else {
            0
        };
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << hole);
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    true
}

#[derive(Clone, Copy)]
struct HtoState {
    board: FastBoard,
    held: Option<u8>,
    q_cur: u16,
    spawn_cur: u16,
    rem_g: u16,
    nds: u16,
    score: i64,
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct DedupKey {
    board: FastBoard,
    held: Option<u8>,
    q_cur: u16,
    rem_g: u16,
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

/// Replay a CompactGame and capture all step states + per-step (lines, ds).
fn replay_states(
    g: &CompactGame,
    fst: &FastShapeTable,
) -> (Vec<HtoState>, Vec<u8>, Vec<(u8, u8)>) {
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
        states.push(HtoState {
            board: b,
            held,
            q_cur: q_cur as u16,
            spawn_cur: spawn_cur as u16,
            rem_g,
            nds,
            score: 0,
        });

        let did_hold = mv[0] != 0;
        let color_idx = mv[1];
        let rot = mv[2];
        let ni = mv[3] as i8 as i16;
        let nj = mv[4] as i8 as i16;
        let n_spawn = mv[5] as usize;

        let cur0 = q.get(q_cur).copied();
        let (l, ds) = if rot == 255 {
            // Board override
            let ov = g
                .overrides
                .iter()
                .find(|x| x.0 as usize == step)
                .expect("override missing");
            b = FastBoard::empty();
            b.rows = ov.1;
            b.garbage_rows = ov.2;
            for (r, &bits) in ov.3.iter().enumerate() {
                if r < 32 {
                    b.data[r] = bits;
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

        // Exact replay spawn using recorded n_spawn
        if n_spawn > 0 {
            let old_rows = b.rows as usize;
            for r in (0..old_rows).rev() {
                if r + n_spawn < 32 {
                    b.data[r + n_spawn] = b.data[r];
                }
            }
            for k in 0..n_spawn {
                let hole = g.spawn_holes.get(spawn_cur).copied().unwrap_or(0) as usize;
                spawn_cur += 1;
                b.data[n_spawn - 1 - k] = 0xFFFFu16 & !(1u16 << hole);
            }
            b.rows = (old_rows + n_spawn).min(31) as u8;
            b.garbage_rows = (b.garbage_rows as usize + n_spawn) as u8;
        }
    }

    states.push(HtoState {
        board: b,
        held,
        q_cur: q_cur as u16,
        spawn_cur: spawn_cur as u16,
        rem_g,
        nds,
        score: 0,
    });
    (states, q, step_ld)
}

/// Pure-CPU deterministic beam search from `start` up to `max_steps` plies.
/// Returns `Some(steps_to_win)` if `rem_g == 0` is reached within `max_steps`,
/// plus `(best_leaf_rem_g, best_leaf_eval)` at `max_steps`.
fn run_hto_beam(
    start: HtoState,
    q: &[u8],
    spawn_holes: &[u8],
    max_steps: usize,
    beam_w: usize,
    use_mlp: bool,
    fst: &FastShapeTable,
    sm: &SpatialValueModel,
) -> (Option<usize>, u16, i64, usize) {
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(64);
    let mut beam = vec![start];
    let mut next_beam: Vec<HtoState> = Vec::with_capacity(beam_w * 32);
    let mut seen: HashSet<DedupKey, FxBuild> =
        HashSet::with_capacity_and_hasher(beam_w * 32, FxBuild::default());
    let mut nodes_eval = 0usize;

    for step in 1..=max_steps {
        next_beam.clear();
        seen.clear();
        for st in &beam {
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
                if rem2 == 0 {
                    return (Some(step), 0, 0, nodes_eval);
                }
                let mut sc2 = st.spawn_cur as usize;
                if !spawn_exact_holes(&mut b2, rem2, l2, spawn_holes, &mut sc2) {
                    continue;
                }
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
                let ev = if use_mlp {
                    sm.evaluate_board_with_bag(&b2, rem2, in_hand, av)
                } else {
                    sm.evaluate_linear_board_with_bag_no_pe(&b2, rem2, in_hand, av)
                };
                nodes_eval += 1;
                next_beam.push(HtoState {
                    board: b2,
                    held: h2,
                    q_cur: nqc as u16,
                    spawn_cur: sc2 as u16,
                    rem_g: rem2,
                    nds: st.nds + l2.saturating_sub(ds2) as u16,
                    score: ev,
                });
            }
        }
        if next_beam.is_empty() {
            break;
        }
        if next_beam.len() > beam_w {
            next_beam.select_nth_unstable_by_key(beam_w, |s| s.score);
            next_beam.truncate(beam_w);
        }
        std::mem::swap(&mut beam, &mut next_beam);
    }

    if let Some(best) = beam.iter().min_by_key(|s| s.score) {
        (None, best.rem_g, best.score, nodes_eval)
    } else {
        (None, 100, i64::MAX / 4, nodes_eval)
    }
}

fn main() {
    let n_games: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);

    let fst = FastShapeTable::new_srs();
    let mut sm = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    sm.prepare_fast();

    let all_games: Vec<CompactGame> = serde_json::from_str(
        &fs::read_to_string("scripts/polaris195_compact.json").expect("read polaris195"),
    )
    .expect("parse");

    // STRICTLY EXCLUDE gi % 10 == 0 (held-out 2,142-decision Polaris validation set!)
    let train_games: Vec<&CompactGame> = all_games
        .iter()
        .enumerate()
        .filter(|(gi, _)| gi % 10 != 0)
        .map(|(_, g)| g)
        .take(n_games)
        .collect();

    println!(
        "=== Pure-CPU HTO Feasibility Benchmark on {} Polaris TRAIN games (val gi%10==0 strictly excluded) ===",
        train_games.len()
    );

    // 1. Endgame Exact-Info HTO (from first step where rem_g == garbage_rows <= 9)
    let t_eg = Instant::now();
    let mut eg_improved = 0usize;
    let mut eg_saved_sum = 0i64;
    let mut eg_orig_sum = 0usize;
    let mut eg_opt_sum = 0usize;
    let mut eg_max_save = 0i64;
    let mut eg_evals = 0usize;

    // 2. Midgame 10-ply Local-Window HTO around first high-NDS/0-DS turn near step 40..120
    let mut mw_tested = 0usize;
    let mut mw_better_remg = 0usize;
    let mut mw_better_score = 0usize;
    let mut mw_gain_pcs_sum = 0.0f64;
    let mut mw_ms_sum = 0.0f64;

    // 3. Full-Game Omniscient Beam HTO (W=128 linear, W=512 linear)
    let mut pol_pcs_sum = 0usize;
    let mut w128_ok = 0usize;
    let mut w128_pcs_sum = 0usize;
    let mut w128_le161 = 0usize;
    let mut w128_min = 999usize;
    let mut w128_ms = 0.0f64;

    let mut w512_ok = 0usize;
    let mut w512_pcs_sum = 0usize;
    let mut w512_le161 = 0usize;
    let mut w512_min = 999usize;
    let mut w512_ms = 0.0f64;

    for g in &train_games {
        let (states, q, step_ld) = replay_states(g, &fst);
        let orig_pcs = g.moves.len();
        pol_pcs_sum += orig_pcs;

        // --- Regime 1: Endgame HTO (rem_g == garbage_rows && rem_g <= 9) ---
        if let Some(eg_step) = states
            .iter()
            .position(|s| s.rem_g > 0 && s.rem_g <= 9 && s.rem_g == s.board.garbage_rows as u16)
        {
            let orig_tail = orig_pcs - eg_step;
            let (win_opt, _, _, evs) = run_hto_beam(
                states[eg_step],
                &q,
                &g.spawn_holes,
                orig_tail.saturating_sub(1),
                512,
                false,
                &fst,
                &sm,
            );
            eg_evals += evs;
            eg_orig_sum += orig_tail;
            if let Some(w) = win_opt {
                eg_improved += 1;
                let save = (orig_tail - w) as i64;
                eg_saved_sum += save;
                eg_max_save = eg_max_save.max(save);
                eg_opt_sum += w;
            } else {
                eg_opt_sum += orig_tail;
            }
        }

        // --- Regime 2: Midgame 10-ply Local Window around NDS stall ---
        let stall_step = (30..orig_pcs.saturating_sub(25))
            .find(|&t| step_ld[t].0 > step_ld[t].1)
            .unwrap_or(50);
        let t_start = stall_step.saturating_sub(2);
        let win_h = 10usize;
        if t_start + win_h < orig_pcs {
            let orig_end = states[t_start + win_h];
            let in_h = orig_end.held.or_else(|| q.get(orig_end.q_cur as usize).copied());
            let av = avail_mask_exact(orig_end.held, &q, orig_end.q_cur as usize);
            let orig_ev = sm.evaluate_linear_board_with_bag_no_pe(&orig_end.board, orig_end.rem_g, in_h, av);

            let tw = Instant::now();
            let (_win_opt, best_rg, best_ev, _evs) =
                run_hto_beam(states[t_start], &q, &g.spawn_holes, win_h, 256, false, &fst, &sm);
            mw_ms_sum += tw.elapsed().as_secs_f64() * 1000.0;
            mw_tested += 1;
            if best_rg < orig_end.rem_g {
                mw_better_remg += 1;
            }
            if best_ev < orig_ev {
                mw_better_score += 1;
                mw_gain_pcs_sum += (orig_ev - best_ev) as f64 / 100.0;
            }
        }

        // --- Regime 3A: Full-Game Omniscient Beam W=128 (pure CPU full MLP BC-4) ---
        let t1 = Instant::now();
        let (w1, _, _, _) = run_hto_beam(states[0], &q, &g.spawn_holes, orig_pcs + 5, 128, true, &fst, &sm);
        w128_ms += t1.elapsed().as_secs_f64() * 1000.0;
        if let Some(p) = w1 {
            w128_ok += 1;
            w128_pcs_sum += p;
            w128_min = w128_min.min(p);
            if p <= 161 {
                w128_le161 += 1;
            }
        }

        // --- Regime 3B: Full-Game Omniscient Beam W=512 (pure CPU fast linear BC-4) ---
        let t2 = Instant::now();
        let (w2, _, _, _) = run_hto_beam(states[0], &q, &g.spawn_holes, orig_pcs + 5, 512, false, &fst, &sm);
        w512_ms += t2.elapsed().as_secs_f64() * 1000.0;
        if let Some(p) = w2 {
            w512_ok += 1;
            w512_pcs_sum += p;
            w512_min = w512_min.min(p);
            if p <= 161 {
                w512_le161 += 1;
            }
        }
    }

    let n = train_games.len() as f64;
    let eg_ms = t_eg.elapsed().as_secs_f64() * 1000.0;
    println!("\n[1] Endgame Exact-Info HTO (rem_g == g <= 9, W=512, 0 future hole peeking):");
    println!(
        "    improved={}/{} ({:.1}%) | orig_tail={:.2} -> opt_tail={:.2} (avg_save={:.2} pcs, max_save={}) | {:.1} ms/game ({} evals)",
        eg_improved,
        train_games.len(),
        100.0 * eg_improved as f64 / n,
        eg_orig_sum as f64 / n,
        eg_opt_sum as f64 / n,
        eg_saved_sum as f64 / n,
        eg_max_save,
        (eg_ms - mw_ms_sum - w128_ms - w512_ms).max(0.1) / n,
        eg_evals / train_games.len().max(1),
    );

    println!("\n[2] Midgame 10-ply Local-Window HTO (around NDS stall, W=256):");
    println!(
        "    better_rem_g={}/{} ({:.1}%) | better_V={}/{} ({:.1}%) | avg_V_gain={:.2} pcs | {:.1} ms/window",
        mw_better_remg,
        mw_tested,
        100.0 * mw_better_remg as f64 / mw_tested.max(1) as f64,
        mw_better_score,
        mw_tested,
        100.0 * mw_better_score as f64 / mw_tested.max(1) as f64,
        mw_gain_pcs_sum / mw_tested.max(1) as f64,
        mw_ms_sum / mw_tested.max(1) as f64,
    );

    println!("\n[3] Full-Game Omniscient Beam HTO vs Polaris (mean={:.2} pcs):", pol_pcs_sum as f64 / n);
    println!(
        "    W=128 (linear BC-4): ok={}/{} mean={:.2} min={} <=161:{} | {:.1} ms/game ({:.1}s for 772 games on 2 cores)",
        w128_ok,
        train_games.len(),
        w128_pcs_sum as f64 / w128_ok.max(1) as f64,
        w128_min,
        w128_le161,
        w128_ms / n,
        (w128_ms / n) * 772.0 / 2000.0,
    );
    println!(
        "    W=512 (linear BC-4): ok={}/{} mean={:.2} min={} <=161:{} | {:.1} ms/game ({:.1}s for 772 games on 2 cores)",
        w512_ok,
        train_games.len(),
        w512_pcs_sum as f64 / w512_ok.max(1) as f64,
        w512_min,
        w512_le161,
        w512_ms / n,
        (w512_ms / n) * 772.0 / 2000.0,
    );
}
