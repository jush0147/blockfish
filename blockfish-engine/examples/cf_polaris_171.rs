use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
        spatial_val::{extract_spatial_features_ex, SpatialValueModel, DENSE_DIM, SPARSE_DIM},
        BagTracker, GameContext, IsMctsConfig, IsMctsSearcher, Snapshot,
    },
    BasicMatrix, Color,
};
use serde::Deserialize;
use std::convert::TryFrom;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
struct Placement {
    placement_index: usize,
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

fn fast_board_to_basic_matrix(b: &FastBoard) -> BasicMatrix {
    let mut mat = BasicMatrix::with_cols(10);
    for r in 0..(b.rows as usize).min(20) {
        let bits = b.data[r] & 0x3FF;
        for c in 0..10 {
            if (bits & (1u16 << c)) != 0 {
                mat.set((r as u16, c as u16));
            }
        }
    }
    mat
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
fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let x = *state;
    x ^ (x >> 33)
}

fn sample_future_pieces(init_bag_mask: u8, n: usize, seed: u64) -> Vec<u8> {
    let mut rng = seed ^ 0x9E3779B97F4A7C15;
    let mut bag = if init_bag_mask == 0 { 0x7Fu8 } else { init_bag_mask };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut bits = [0u8; 7];
        let mut cnt = 0usize;
        let mut m = bag;
        while m != 0 {
            bits[cnt] = m.trailing_zeros() as u8;
            cnt += 1;
            m &= m - 1;
        }
        for i in (1..cnt).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            bits.swap(i, j);
        }
        for &p in &bits[..cnt] {
            if out.len() < n {
                out.push(p);
            }
        }
        bag = 0x7F;
    }
    out
}

fn sample_future_holes(init_last_hole: u8, n: usize, seed: u64) -> Vec<u8> {
    let mut rng = seed ^ 0xBF58476D1CE4E5B9;
    let mut prev = init_last_hole;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let r = (next_u64(&mut rng) as u8) % 9;
        let h = if r >= prev { r + 1 } else { r };
        out.push(h);
        prev = h;
    }
    out
}

/// Insert `num` garbage rows at the bottom of `b`, using `holes[hole_cursor..]`
fn spawn_garbage_rows(b: &mut FastBoard, num: usize, holes: &[u8], hole_cursor: &mut usize) -> bool {
    if num == 0 {
        return false;
    }
    let cur_rows = b.rows as usize;
    if cur_rows + num >= 24 {
        return true; // topout
    }
    for r in (0..cur_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    // Insert bottom-up so each successive row goes below the previous one,
    // matching Matrix::insert_below called `num` times.
    // Call 1 puts holes[0] at row 0; Call 2 pushes holes[0] to row 1 and puts holes[1] at row 0...
    // So after `num` calls, row (num - 1 - k) has holes[k].
    for k in 0..num {
        let h = holes[*hole_cursor % holes.len()];
        *hole_cursor += 1;
        let row_bits = 0xFFFFu16 & !(1u16 << h);
        b.data[num - 1 - k] = row_bits;
    }
    b.rows = (cur_rows + num) as u8;
    b.garbage_rows = b.garbage_rows.saturating_add(num as u8);
    b.rows >= 20
}

fn run_crn_continuation(
    fst: &FastShapeTable,
    mcts: &mut IsMctsSearcher,
    cfg: &IsMctsConfig,
    root_board: &FastBoard,
    hold0: Option<u8>,
    vis_q: &[u8],
    rem_g0: u16,
    first_move: FastPlace,
    future_pieces: &[u8],
    future_holes: &[u8],
) -> (u16, u16, bool) {
    // Full queue: visible queue + future_pieces
    let mut full_q: Vec<u8> = Vec::with_capacity(vis_q.len() + future_pieces.len());
    full_q.extend_from_slice(vis_q);
    full_q.extend_from_slice(future_pieces);

    let mut b = *root_board;
    let mut rem_g = rem_g0;
    let mut hold = hold0;
    let mut q_pos = 0usize;
    let mut hole_cursor = 0usize;
    let mut pieces_used = 0u16;
    let mut nds_used = 0u16;

    // Track bag state cleanly starting from root_board observation
    let mut bt = BagTracker::new();
    let init_hold_c = hold.map(|i| idx_to_color(i as usize));
    let init_vis_c: Vec<Color> = full_q[..6.min(full_q.len())]
        .iter()
        .map(|&i| idx_to_color(i as usize))
        .collect();
    let _ = bt.observe(init_hold_c, &init_vis_c);

    // Apply first_move
    {
        let o = &fst.shapes[first_move.color_idx as usize].orients[first_move.tf.2 as usize];
        let (lines, ds, _) = b.place_and_sift(o, first_move.norm_i, first_move.norm_j);
        pieces_used += 1;
        nds_used += lines.saturating_sub(ds) as u16;
        rem_g = rem_g.saturating_sub(ds as u16);

        let cur = full_q.get(q_pos).copied();
        if hold.is_some() {
            if first_move.did_hold {
                hold = cur;
                q_pos += 1;
            } else {
                q_pos += 1;
            }
        } else if first_move.did_hold {
            hold = cur;
            q_pos += 2;
        } else {
            q_pos += 1;
        }

        if rem_g == 0 {
            return (pieces_used, nds_used, false);
        }
        if b.rows >= 20 {
            return (pieces_used + rem_g * 3, nds_used, true);
        }
        // Exact block-stacker Cheese::generate rule: comboing (lines > 0) => target 4, else target 9
        let target_h = if lines > 0 { 4usize } else { 9usize };
        let g_cur = b.garbage_rows as usize;
        let unspawned = (rem_g as usize).saturating_sub(g_cur);
        let to_spawn = target_h.saturating_sub(g_cur).min(unspawned);
        if spawn_garbage_rows(&mut b, to_spawn, future_holes, &mut hole_cursor) {
            return (pieces_used + rem_g * 3, nds_used, true);
        }
    }

    // Play out remaining game with legal p=5 SO-ISMCTS
    while rem_g > 0 && pieces_used < 280 && q_pos + 6 < full_q.len() {
        let h_c = hold.map(|i| idx_to_color(i as usize));
        let vis_c: Vec<Color> = full_q[q_pos..(q_pos + 6)]
            .iter()
            .map(|&i| idx_to_color(i as usize))
            .collect();
        let bag_mask = bt.observe(h_c, &vis_c);
        let snap = Snapshot {
            hold: h_c,
            queue: vis_c,
            matrix: fast_board_to_basic_matrix(&b),
        };
        let ctx = GameContext {
            garbage_rows: Some(b.garbage_rows as u16),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(bag_mask),
        };
        let res = mcts.search_with_ctx(&snap, ctx, cfg);
        let Some(fp) = res.best_place else {
            return (pieces_used + rem_g * 3, nds_used, true);
        };
        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
        let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
        pieces_used += 1;
        nds_used += lines.saturating_sub(ds) as u16;
        rem_g = rem_g.saturating_sub(ds as u16);

        let cur = full_q.get(q_pos).copied();
        if hold.is_some() {
            if fp.did_hold {
                hold = cur;
                q_pos += 1;
            } else {
                q_pos += 1;
            }
        } else if fp.did_hold {
            hold = cur;
            q_pos += 2;
        } else {
            q_pos += 1;
        }

        if rem_g == 0 {
            return (pieces_used, nds_used, false);
        }
        if b.rows >= 20 {
            return (pieces_used + rem_g * 3, nds_used, true);
        }
        let target_h = if lines > 0 { 4usize } else { 9usize };
        let g_cur = b.garbage_rows as usize;
        let unspawned = (rem_g as usize).saturating_sub(g_cur);
        let to_spawn = target_h.saturating_sub(g_cur).min(unspawned);
        if spawn_garbage_rows(&mut b, to_spawn, future_holes, &mut hole_cursor) {
            return (pieces_used + rem_g * 3, nds_used, true);
        }
    }
    (pieces_used + rem_g * 3, nds_used, rem_g > 0)
}

#[derive(Clone)]
struct Disagreement {
    game: String,
    step: usize,
    rem_g0: u16,
    root_board: FastBoard,
    hold0: Option<u8>,
    vis_q: Vec<u8>,
    bag_mask: u8,
    last_hole: u8,
    pol_fp: FastPlace,
    mcts_fp: FastPlace,
    ds_pol: u8,
    nds_pol: u8,
    ds_mcts: u8,
    nds_mcts: u8,
    cov_pol: f32,
    cov_mcts: f32,
    h1_pol: f32,
    h1_mcts: f32,
    stack_pol: f32,
    stack_mcts: f32,
}

struct CfResult {
    idx: usize,
    dp: f64,     // mean(pcs_pol - pcs_mcts), negative = Polaris better
    dnds: f64,   // mean(nds_pol - nds_mcts)
    pcs_pol: f64,
    pcs_mcts: f64,
    top_pol: usize,
    top_mcts: usize,
}

fn summarize_bucket(name: &str, items: &[(f64, f64)]) {
    let n = items.len();
    if n == 0 {
        println!("  {:42} n=  0", name);
        return;
    }
    let mean_dp = items.iter().map(|x| x.0).sum::<f64>() / n as f64;
    let mean_dnds = items.iter().map(|x| x.1).sum::<f64>() / n as f64;
    let var = if n > 1 {
        items.iter().map(|x| (x.0 - mean_dp).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    let se = (var / n as f64).sqrt();
    let t = if se > 1e-9 { mean_dp / se } else { 0.0 };
    let pol_win = items.iter().filter(|x| x.0 < -1e-6).count();
    let tie = items.iter().filter(|x| x.0.abs() <= 1e-6).count();
    let mcts_win = items.iter().filter(|x| x.0 > 1e-6).count();
    println!(
        "  {:42} n={:3}  dP={:+6.2}±{:<4.2} (t={:+5.2})  dNDS={:+5.2}  W/T/L={:3}/{:2}/{:3}",
        name, n, mean_dp, se, t, mean_dnds, pol_win, tie, mcts_win
    );
}

fn main() {
    let t0 = Instant::now();
    let dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5b8bc3a0-1602-4bc4-854f-7876246961f1/scratch/jrr/all7";
    let mut paths: Vec<String> = fs::read_dir(dir)
        .expect("read all7")
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().to_string())
        .filter(|p| p.ends_with(".json"))
        .collect();
    paths.sort();

    let mut bc4 = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    bc4.prepare_fast();
    let bc4 = Arc::new(bc4);

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut active_buf = [0u16; SPARSE_DIM];
    let mut dense_pol = [0.0f32; DENSE_DIM];
    let mut dense_mcts = [0.0f32; DENSE_DIM];

    let mut mcts_detect = IsMctsSearcher::new_srs();
    let mut cfg_detect = IsMctsConfig::default();
    cfg_detect.spatial_model = Some(bc4.clone());
    cfg_detect.simulations = 1200;
    cfg_detect.max_depth = 12;
    cfg_detect.split_tail_preview = false;
    cfg_detect.steady_g4 = true;
    cfg_detect.use_endgame_solver = true;
    cfg_detect.use_transposition = true;
    cfg_detect.dag_propagate_parents = true;
    cfg_detect.cpw_alpha = 0.0;

    let mut disagrees: Vec<Disagreement> = Vec::new();
    let mut reachable = 0usize;

    for path in &paths {
        let game = path.split('/').last().unwrap_or("?").replace(".placements.json", "");
        let raw = fs::read_to_string(path).expect("read json");
        let pls: Vec<Placement> = serde_json::from_str(&raw).expect("parse json");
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
            let hold0 = hold_col.map(|c| color_to_idx(c) as u8);
            let vis_q: Vec<u8> = q_cols.iter().map(|&c| color_to_idx(c) as u8).collect();
            let cur0 = vis_q.first().copied();
            let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };

            pgen.generate_for_state(&fst, &root_board, cur0, c_h0, &mut places);
            let mut pol_idx: Option<usize> = None;
            for (pi, &fp) in places.iter().enumerate() {
                let mut b2 = root_board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                if fp.did_hold == pl.hold_used
                    && l2 as usize == pl.lines_cleared
                    && ds2 as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&b2, &target_board)
                {
                    pol_idx = Some(pi);
                    break;
                }
            }
            let Some(mi) = pol_idx else { continue; };
            reachable += 1;
            let pol_fp = places[mi];

            let snap = Snapshot {
                hold: hold_col,
                queue: q_cols,
                matrix: fast_board_to_basic_matrix(&root_board),
            };
            let ctx = GameContext {
                garbage_rows: Some(pl.garbage_height_before_lock),
                remaining_garbage: Some(pl.lines_remaining_before),
                next_bag_mask: Some(bag_mask),
            };
            let r_b = mcts_detect.search_with_ctx(&snap, ctx, &cfg_detect);
            let Some(bfp) = r_b.best_place else { continue; };

            let mut bm = root_board;
            let om = &fst.shapes[bfp.color_idx as usize].orients[bfp.tf.2 as usize];
            let (lm, dsm, _) = bm.place_and_sift(om, bfp.norm_i, bfp.norm_j);
            if bfp.did_hold == pol_fp.did_hold
                && lm as usize == pl.lines_cleared
                && dsm as usize == pl.garbage_lines_cleared_on_turn
                && boards_equal(&bm, &target_board)
            {
                continue;
            }

            let mut bp = root_board;
            let op = &fst.shapes[pol_fp.color_idx as usize].orients[pol_fp.tf.2 as usize];
            let (lp, dsp, _) = bp.place_and_sift(op, pol_fp.norm_i, pol_fp.norm_j);

            extract_spatial_features_ex(
                &bp,
                pl.lines_remaining_before.saturating_sub(dsp as u16),
                None,
                bag_mask,
                false,
                &mut active_buf,
                &mut dense_pol,
            );
            extract_spatial_features_ex(
                &bm,
                pl.lines_remaining_before.saturating_sub(dsm as u16),
                None,
                bag_mask,
                false,
                &mut active_buf,
                &mut dense_mcts,
            );

            let last_hole = if root_board.garbage_rows > 0 {
                (!(root_board.data[0] & 0x3FF) & 0x3FF).trailing_zeros().min(9) as u8
            } else {
                0
            };

            disagrees.push(Disagreement {
                game: game.clone(),
                step: pl.placement_index,
                rem_g0: pl.lines_remaining_before,
                root_board,
                hold0,
                vis_q,
                bag_mask,
                last_hole,
                pol_fp,
                mcts_fp: bfp,
                ds_pol: dsp,
                nds_pol: lp.saturating_sub(dsp),
                ds_mcts: dsm,
                nds_mcts: lm.saturating_sub(dsm),
                cov_pol: dense_pol[23],
                cov_mcts: dense_mcts[23],
                h1_pol: dense_pol[28],
                h1_mcts: dense_mcts[28],
                stack_pol: dense_pol[3],
                stack_mcts: dense_mcts[3],
            });
        }
    }

    println!(
        "Detected {} disagreements out of {} reachable moves in {:.1}s. Running CRN-paired continuations (K=2 worlds, s=200 BC-4)...",
        disagrees.len(),
        reachable,
        t0.elapsed().as_secs_f64()
    );

    let k_worlds = 2usize;
    let mut cfg_roll = cfg_detect.clone();
    cfg_roll.simulations = 200;

    let t1 = Instant::now();
    let n_threads = 2usize;
    let chunk_size = (disagrees.len() + n_threads - 1) / n_threads;
    let mut results: Vec<CfResult> = Vec::with_capacity(disagrees.len());
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, chunk) in disagrees.chunks(chunk_size).enumerate() {
            let base_idx = tid * chunk_size;
            let cfg_t = cfg_roll.clone();
            handles.push(s.spawn(move || {
                let fst_loc = FastShapeTable::new_srs();
                let mut mcts_loc = IsMctsSearcher::new_srs();
                let mut local = Vec::with_capacity(chunk.len());
                for (off, d) in chunk.iter().enumerate() {
                    let idx = base_idx + off;
                    let mut sum_pol = 0.0;
                    let mut sum_mcts = 0.0;
                    let mut sum_nds_pol = 0.0;
                    let mut sum_nds_mcts = 0.0;
                    let mut top_pol = 0usize;
                    let mut top_mcts = 0usize;
                    for w in 0..k_worlds {
                        let seed = ((idx as u64 + 1) * 1_000_003) ^ ((w as u64 + 1) * 0x517CC1B727220A95);
                        let f_pcs = sample_future_pieces(d.bag_mask, 320, seed);
                        let f_holes = sample_future_holes(d.last_hole, 120, seed ^ 0xA5A5A5A5A5A5A5A5);
                        let (pp, np, tp) = run_crn_continuation(
                            &fst_loc,
                            &mut mcts_loc,
                            &cfg_t,
                            &d.root_board,
                            d.hold0,
                            &d.vis_q,
                            d.rem_g0,
                            d.pol_fp,
                            &f_pcs,
                            &f_holes,
                        );
                        let (pm, nm, tm) = run_crn_continuation(
                            &fst_loc,
                            &mut mcts_loc,
                            &cfg_t,
                            &d.root_board,
                            d.hold0,
                            &d.vis_q,
                            d.rem_g0,
                            d.mcts_fp,
                            &f_pcs,
                            &f_holes,
                        );
                        sum_pol += pp as f64;
                        sum_mcts += pm as f64;
                        sum_nds_pol += np as f64;
                        sum_nds_mcts += nm as f64;
                        if tp { top_pol += 1; }
                        if tm { top_mcts += 1; }
                    }
                    let mp = sum_pol / k_worlds as f64;
                    let mm = sum_mcts / k_worlds as f64;
                    local.push(CfResult {
                        idx,
                        dp: mp - mm,
                        dnds: (sum_nds_pol - sum_nds_mcts) / k_worlds as f64,
                        pcs_pol: mp,
                        pcs_mcts: mm,
                        top_pol,
                        top_mcts,
                    });
                }
                local
            }));
        }
        for h in handles {
            results.extend(h.join().unwrap());
        }
    });

    println!(
        "Finished {} CRN-paired continuations ({} half-games) in {:.1}s!\n",
        results.len(),
        results.len() * 2 * k_worlds,
        t1.elapsed().as_secs_f64()
    );

    let top_pol_tot: usize = results.iter().map(|r| r.top_pol).sum();
    let top_mcts_tot: usize = results.iter().map(|r| r.top_mcts).sum();
    println!("Topouts: Polaris_branch={}, MCTS_branch={}", top_pol_tot, top_mcts_tot);

    let all: Vec<(f64, f64)> = results.iter().map(|r| (r.dp, r.dnds)).collect();
    println!("=== CAUSAL COUNTERFACTUAL CONTINUATION SUMMARY (dP < 0 => Polaris move saves pieces) ===");
    summarize_bucket("ALL disagreements", &all);

    let filter = |pred: &dyn Fn(&Disagreement) -> bool| -> Vec<(f64, f64)> {
        results
            .iter()
            .filter(|r| pred(&disagrees[r.idx]))
            .map(|r| (r.dp, r.dnds))
            .collect()
    };

    println!("\n--- By Immediate Garbage Clear (DS) ---");
    summarize_bucket("ds_pol > ds_mcts (Polaris digs NOW)", &filter(&|d| d.ds_pol > d.ds_mcts));
    summarize_bucket("ds_pol == ds_mcts", &filter(&|d| d.ds_pol == d.ds_mcts));
    summarize_bucket("ds_pol < ds_mcts (MCTS digs NOW)", &filter(&|d| d.ds_pol < d.ds_mcts));

    println!("\n--- By Covered Holes Tolerance (cov) ---");
    summarize_bucket("cov_pol > cov_mcts (Polaris rougher)", &filter(&|d| d.cov_pol > d.cov_mcts + 0.5));
    summarize_bucket("cov_pol == cov_mcts", &filter(&|d| (d.cov_pol - d.cov_mcts).abs() <= 0.5));
    summarize_bucket("cov_pol < cov_mcts (Polaris cleaner)", &filter(&|d| d.cov_pol + 0.5 < d.cov_mcts));

    println!("\n--- Interaction: Digging vs Roughness ---");
    summarize_bucket(
        "ds_pol > ds_mcts AND cov_pol > cov_mcts",
        &filter(&|d| d.ds_pol > d.ds_mcts && d.cov_pol > d.cov_mcts + 0.5),
    );
    summarize_bucket(
        "ds_pol > ds_mcts AND cov_pol <= cov_mcts",
        &filter(&|d| d.ds_pol > d.ds_mcts && d.cov_pol <= d.cov_mcts + 0.5),
    );
    summarize_bucket(
        "ds_pol == ds_mcts AND cov_pol > cov_mcts",
        &filter(&|d| d.ds_pol == d.ds_mcts && d.cov_pol > d.cov_mcts + 0.5),
    );

    println!("\n--- By NDS Clear ---");
    summarize_bucket("nds_pol > nds_mcts", &filter(&|d| d.nds_pol > d.nds_mcts));
    summarize_bucket("nds_pol == nds_mcts", &filter(&|d| d.nds_pol == d.nds_mcts));
    summarize_bucket("nds_pol < nds_mcts", &filter(&|d| d.nds_pol < d.nds_mcts));
    summarize_bucket(
        "MCTS does pure_nds (ds=0,nds>0) Pol doesn't",
        &filter(&|d| d.ds_mcts == 0 && d.nds_mcts > 0 && !(d.ds_pol == 0 && d.nds_pol > 0)),
    );

    println!("\n--- By Hold & Game Phase ---");
    summarize_bucket("hold_pol != hold_mcts", &filter(&|d| d.pol_fp.did_hold != d.mcts_fp.did_hold));
    summarize_bucket("rem_g0 <= 15 (Endgame)", &filter(&|d| d.rem_g0 <= 15));
    summarize_bucket("16 <= rem_g0 <= 50 (Midgame)", &filter(&|d| d.rem_g0 >= 16 && d.rem_g0 <= 50));
    summarize_bucket("rem_g0 > 50 (Early)", &filter(&|d| d.rem_g0 > 50));

    let mut sorted: Vec<&CfResult> = results.iter().collect();
    sorted.sort_by(|a, b| a.dp.partial_cmp(&b.dp).unwrap());

    println!("\n=== TOP 12 LARGEST POLARIS SINGLE-MOVE WINS (dP < 0) ===");
    for r in sorted.iter().take(12) {
        let d = &disagrees[r.idx];
        println!(
            "  {:7} step={:3} rem={:2} | dP={:+5.1} (pol={:5.1} vs mcts={:5.1}) dNDS={:+4.1} | ds:{}/{} nds:{}/{} cov:{:.0}/{:.0} h1:{:.0}/{:.0} hold:{}/{}",
            d.game, d.step, d.rem_g0, r.dp, r.pcs_pol, r.pcs_mcts, r.dnds,
            d.ds_pol, d.ds_mcts, d.nds_pol, d.nds_mcts, d.cov_pol, d.cov_mcts, d.h1_pol, d.h1_mcts,
            d.pol_fp.did_hold as u8, d.mcts_fp.did_hold as u8
        );
    }

    println!("\n=== TOP 6 LARGEST MCTS SINGLE-MOVE WINS (dP > 0) ===");
    for r in sorted.iter().rev().take(6) {
        let d = &disagrees[r.idx];
        println!(
            "  {:7} step={:3} rem={:2} | dP={:+5.1} (pol={:5.1} vs mcts={:5.1}) dNDS={:+4.1} | ds:{}/{} nds:{}/{} cov:{:.0}/{:.0} h1:{:.0}/{:.0} hold:{}/{}",
            d.game, d.step, d.rem_g0, r.dp, r.pcs_pol, r.pcs_mcts, r.dnds,
            d.ds_pol, d.ds_mcts, d.nds_pol, d.nds_mcts, d.cov_pol, d.cov_mcts, d.h1_pol, d.h1_mcts,
            d.pol_fp.did_hold as u8, d.mcts_fp.did_hold as u8
        );
    }
}
