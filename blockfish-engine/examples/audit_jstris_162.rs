use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlaceGen, FastShapeTable},
        spatial_val::{extract_spatial_features_ex, SpatialValueModel, DENSE_DIM, SPARSE_DIM},
        BagTracker, GameContext, IsMctsConfig, IsMctsSearcher, Snapshot,
    },
    BasicMatrix, Color,
};
use serde::Deserialize;
use std::convert::TryFrom;
use std::fs;
use std::sync::Arc;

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
        let mut bits = 0xFC00u16; // EMPTY_ROW high bits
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

fn ascii_to_basic_matrix(rows_top_down: &[String]) -> BasicMatrix {
    let mut mat = BasicMatrix::with_cols(10);
    for (idx, line) in rows_top_down.iter().enumerate() {
        let r = (19 - idx) as u16;
        for (c, ch) in line.chars().take(10).enumerate() {
            if ch != '.' {
                mat.set((r, c as u16));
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

fn feat_name(j: usize) -> &'static str {
    match j {
        0 => "rem_garbage",
        1 => "g_rows",
        2 => "pe_net",
        3 => "stack_cells",
        4 => "stack_cells_row_g",
        5 => "stack_cells_above1",
        6 => "stack_cells_above2",
        7 => "upper_cells",
        18 => "max_stack_h",
        19 => "min_stack_h",
        20 => "stack_h_sq",
        21 => "stack_over2_sq",
        22 => "ex13_sq",
        23 => "covered_holes",
        24 => "hole_rows",
        25 => "blocks_over_holes",
        26 => "shallow_holes",
        27 => "bottom_covered_holes",
        28 => "h1_blocks",
        29 => "h1_height",
        30 => "h1_empty_blocking",
        31 => "h1_narrow_1",
        32 => "h1_narrow_2plus",
        33 => "h1_fit_cnt",
        34 => "hand_fits_h1",
        35 => "bag_fit_frac",
        36 => "h2_blocks",
        37 => "h2_empty_blocking",
        38 => "h2_extra_empty",
        39 => "h2_narrow_1",
        40 => "h2_narrow_2plus",
        41 => "h2_fit_cnt",
        42 => "h3_blocks",
        45 => "cells_to_uncover_h1",
        46 => "cells_to_uncover_h12",
        47 => "bumpiness",
        48 => "sharp_diff",
        49 => "row_transitions",
        50 => "col_transitions",
        51 => "i_dep_depth",
        52 => "i_dep_cols",
        53 => "two_well_cnt",
        54 => "clean_o_spots",
        55 => "total_o_spots",
        56 => "near_full_9",
        57 => "near_full_8",
        58 => "row_g_9_aligned",
        59 => "row_g_8_aligned",
        60 => "row_g_clearable_h1",
        61 => "clean_skim_rows",
        62 => "parity_diff",
        63 => "pillars_2plus",
        64 => "h12_adj_overhangs",
        65 => "max_cliff_around_h1",
        66 => "o_trapped",
        67 => "avail_cnt",
        68 => "no_i_when_i_only",
        _ => "other_dense",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let paths: Vec<String> = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        vec![
            "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5b8bc3a0-1602-4bc4-854f-7876246961f1/scratch/jrr/out_1/placements.json".to_string(),
            "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5b8bc3a0-1602-4bc4-854f-7876246961f1/scratch/jrr/out_2/placements.json".to_string(),
        ]
    };

    let mut bc4 = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    bc4.prepare_fast();
    let bc4 = Arc::new(bc4);

    let mut elite = SpatialValueModel::load_from_file("models/spatial_m5005_elite.txt").expect("load elite");
    elite.prepare_fast();
    let elite = Arc::new(elite);

    let fst = FastShapeTable::new_srs();
    let mut pgen = FastPlaceGen::new();
    let mut places = Vec::with_capacity(128);
    let mut active_buf = [0u16; SPARSE_DIM];
    let mut dense_buf = [0.0f32; DENSE_DIM];

    let mut mcts = IsMctsSearcher::new_srs();
    let mut cfg_bc4 = IsMctsConfig::default();
    cfg_bc4.spatial_model = Some(bc4.clone());
    cfg_bc4.simulations = 1200;
    cfg_bc4.max_depth = 12;
    cfg_bc4.split_tail_preview = false;
    cfg_bc4.steady_g4 = true;
    cfg_bc4.use_endgame_solver = true;
    cfg_bc4.use_transposition = true;
    cfg_bc4.dag_propagate_parents = true;
    cfg_bc4.cpw_alpha = 0.0;

    let mut cfg_el = cfg_bc4.clone();
    cfg_el.spatial_model = Some(elite.clone());

    let mut total_moves = 0usize;
    let mut reachable_moves = 0usize;
    let mut bc4_1p_top1 = 0usize;
    let mut bc4_1p_top3 = 0usize;
    let mut el_1p_top1 = 0usize;
    let mut el_1p_top3 = 0usize;
    let mut bc4_mcts_top1 = 0usize;
    let mut el_mcts_top1 = 0usize;
    let mut bc4_mcts_in_top16 = 0usize;

    let mut diff_sum = [0.0f64; DENSE_DIM];
    let mut diff_sq = [0.0f64; DENSE_DIM];
    let mut disagree_n = 0usize;
    let mut dv_sum = 0.0f64;
    let mut nds_expert_disagree = 0i64;
    let mut nds_bc4_disagree = 0i64;
    let mut ds_expert_disagree = 0i64;
    let mut ds_bc4_disagree = 0i64;

    let mut m_diff_sum = [0.0f64; DENSE_DIM];
    let mut m_diff_sq = [0.0f64; DENSE_DIM];
    let mut m_disagree_n = 0usize;
    let mut m_nds_exp = 0i64;
    let mut m_nds_mcts = 0i64;
    let mut m_ds_exp = 0i64;
    let mut m_ds_mcts = 0i64;
    let mut g_le3_cnt = 0usize;

    for path in &paths {
        let raw = fs::read_to_string(path).expect("read placements");
        let pls: Vec<Placement> = serde_json::from_str(&raw).expect("parse placements");
        let mut bt = BagTracker::new();
        let mut g_reach = 0usize;
        let mut g_bc4_mcts = 0usize;
        let mut g_el_mcts = 0usize;

        for pl in &pls {
            total_moves += 1;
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
            let hold0 = hold_col.map(|c| color_to_idx(c) as u8);
            let vis_q: Vec<u8> = q_cols.iter().map(|&c| color_to_idx(c) as u8).collect();
            let cur0 = vis_q.first().copied();
            let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };

            pgen.generate_for_state(&fst, &root_board, cur0, c_h0, &mut places);
            let mut match_idx: Option<usize> = None;
            let mut bc4_scores: Vec<(usize, i64, [f32; DENSE_DIM], u8, u8)> = Vec::with_capacity(places.len());
            let mut el_scores: Vec<(usize, i64)> = Vec::with_capacity(places.len());

            for (pi, &fp) in places.iter().enumerate() {
                let mut b2 = root_board;
                let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                let rem2 = pl.lines_remaining_before.saturating_sub(ds2 as u16);

                if match_idx.is_none()
                    && fp.did_hold == pl.hold_used
                    && l2 as usize == pl.lines_cleared
                    && ds2 as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&b2, &target_board)
                {
                    match_idx = Some(pi);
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
                extract_spatial_features_ex(&b2, rem2, in_hand2, avail2, false, &mut active_buf, &mut dense_buf);
                let v_b = bc4.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2);
                let v_e = elite.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2);
                bc4_scores.push((pi, v_b, dense_buf, l2, ds2));
                el_scores.push((pi, v_e));
            }

            let Some(mi) = match_idx else {
                println!(
                    "  [UNREACHABLE by FastPlaceGen] file={} step={} piece={} hold={} l={} ds={}",
                    path.split('/').rev().nth(1).unwrap_or("?"),
                    pl.placement_index,
                    obs.active_piece,
                    pl.hold_used,
                    pl.lines_cleared,
                    pl.garbage_lines_cleared_on_turn
                );
                continue;
            };
            reachable_moves += 1;
            g_reach += 1;

            // 1-ply ranks
            let exp_vb = bc4_scores[mi].1;
            let exp_dense = bc4_scores[mi].2;
            let exp_l = bc4_scores[mi].3;
            let exp_ds = bc4_scores[mi].4;
            bc4_scores.sort_by_key(|x| x.1);
            let rank_b = bc4_scores.iter().position(|x| x.0 == mi).unwrap();
            if rank_b == 0 { bc4_1p_top1 += 1; }
            if rank_b < 3 { bc4_1p_top3 += 1; }

            el_scores.sort_by_key(|x| x.1);
            let rank_e = el_scores.iter().position(|x| x.0 == mi).unwrap();
            if rank_e == 0 { el_1p_top1 += 1; }
            if rank_e < 3 { el_1p_top3 += 1; }

            if rank_b != 0 {
                let best = &bc4_scores[0];
                disagree_n += 1;
                dv_sum += (exp_vb - best.1) as f64;
                nds_expert_disagree += (exp_l - exp_ds) as i64;
                nds_bc4_disagree += (best.3 - best.4) as i64;
                ds_expert_disagree += exp_ds as i64;
                ds_bc4_disagree += best.4 as i64;
                for j in 0..DENSE_DIM {
                    let d = (exp_dense[j] - best.2[j]) as f64;
                    diff_sum[j] += d;
                    diff_sq[j] += d * d;
                }
            }

            // SO-ISMCTS s=1200 comparison
            let snap = Snapshot {
                hold: hold_col,
                queue: q_cols,
                matrix: ascii_to_basic_matrix(&obs.board_ascii),
            };
            let ctx = GameContext {
                garbage_rows: Some(pl.garbage_height_before_lock),
                remaining_garbage: Some(pl.lines_remaining_before),
                next_bag_mask: Some(bag_mask),
            };
            let target_fp = places[mi];
            if pl.garbage_height_before_lock <= 3 && pl.lines_remaining_before > pl.garbage_height_before_lock {
                g_le3_cnt += 1;
            }
            let r_b = mcts.search_with_ctx(&snap, ctx, &cfg_bc4);
            if let Some(bfp) = r_b.best_place {
                let mut bb = root_board;
                let oo = &fst.shapes[bfp.color_idx as usize].orients[bfp.tf.2 as usize];
                let (bl, bds, _) = bb.place_and_sift(oo, bfp.norm_i, bfp.norm_j);
                if bfp.did_hold == target_fp.did_hold
                    && bl as usize == pl.lines_cleared
                    && bds as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&bb, &target_board)
                {
                    bc4_mcts_top1 += 1;
                    g_bc4_mcts += 1;
                } else {
                    m_disagree_n += 1;
                    m_nds_exp += (exp_l - exp_ds) as i64;
                    m_nds_mcts += (bl - bds) as i64;
                    m_ds_exp += exp_ds as i64;
                    m_ds_mcts += bds as i64;
                    let rem_m = pl.lines_remaining_before.saturating_sub(bds as u16);
                    let (held_m, qs_m) = if hold0.is_some() {
                        if bfp.did_hold { (cur0, 1usize) } else { (hold0, 1usize) }
                    } else if bfp.did_hold {
                        (cur0, 2usize)
                    } else {
                        (None, 1usize)
                    };
                    let rv_m = if qs_m < vis_q.len() { &vis_q[qs_m..] } else { &[] };
                    let ih_m = held_m.or_else(|| rv_m.first().copied());
                    let av_m = avail_mask_from_vis(held_m, rv_m, bag_mask);
                    extract_spatial_features_ex(&bb, rem_m, ih_m, av_m, false, &mut active_buf, &mut dense_buf);
                    for j in 0..DENSE_DIM {
                        let d = (exp_dense[j] - dense_buf[j]) as f64;
                        m_diff_sum[j] += d;
                        m_diff_sq[j] += d * d;
                    }
                }
            }
            if r_b.root_candidates.iter().any(|c| {
                let cfp = c.0;
                let mut cb = root_board;
                let oo = &fst.shapes[cfp.color_idx as usize].orients[cfp.tf.2 as usize];
                let (cl, cds, _) = cb.place_and_sift(oo, cfp.norm_i, cfp.norm_j);
                cfp.did_hold == target_fp.did_hold
                    && cl as usize == pl.lines_cleared
                    && cds as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&cb, &target_board)
            }) {
                bc4_mcts_in_top16 += 1;
            }

            let r_e = mcts.search_with_ctx(&snap, ctx, &cfg_el);
            if let Some(efp) = r_e.best_place {
                let mut eb = root_board;
                let oo = &fst.shapes[efp.color_idx as usize].orients[efp.tf.2 as usize];
                let (el, eds, _) = eb.place_and_sift(oo, efp.norm_i, efp.norm_j);
                if efp.did_hold == target_fp.did_hold
                    && el as usize == pl.lines_cleared
                    && eds as usize == pl.garbage_lines_cleared_on_turn
                    && boards_equal(&eb, &target_board)
                {
                    el_mcts_top1 += 1;
                    g_el_mcts += 1;
                }
            }
        }
        println!(
            "Game {} (n={}): FastPlaceGen_reach={}/{} | MCTS_s1200 top1: BC4={}/{} ({:.1}%) Elite={}/{} ({:.1}%)",
            path.split('/').rev().nth(1).unwrap_or("?"),
            pls.len(),
            g_reach,
            pls.len(),
            g_bc4_mcts,
            g_reach,
            100.0 * g_bc4_mcts as f64 / g_reach.max(1) as f64,
            g_el_mcts,
            g_reach,
            100.0 * g_el_mcts as f64 / g_reach.max(1) as f64,
        );
    }

    let r = reachable_moves.max(1) as f64;
    println!("\n=== POOLED JSTRIS 162+167 AUDIT (total={total_moves}, FastPlaceGen_reach={reachable_moves} [{:.2}%]) ===", 100.0 * reachable_moves as f64 / total_moves as f64);
    println!("  1-ply BC-4        : top1={bc4_1p_top1}/{reachable_moves} ({:.1}%) | top3={bc4_1p_top3}/{reachable_moves} ({:.1}%)", 100.0 * bc4_1p_top1 as f64 / r, 100.0 * bc4_1p_top3 as f64 / r);
    println!("  1-ply m5005_elite : top1={el_1p_top1}/{reachable_moves} ({:.1}%) | top3={el_1p_top3}/{reachable_moves} ({:.1}%)", 100.0 * el_1p_top1 as f64 / r, 100.0 * el_1p_top3 as f64 / r);
    println!("  MCTS s=1200 BC-4  : top1={bc4_mcts_top1}/{reachable_moves} ({:.1}%) | in_root_top16={bc4_mcts_in_top16}/{reachable_moves} ({:.1}%)", 100.0 * bc4_mcts_top1 as f64 / r, 100.0 * bc4_mcts_in_top16 as f64 / r);
    println!("  MCTS s=1200 Elite : top1={el_mcts_top1}/{reachable_moves} ({:.1}%)", 100.0 * el_mcts_top1 as f64 / r);

    if disagree_n > 0 {
        let dn = disagree_n as f64;
        println!(
            "\n=== DISAGREEMENT X-RAY (n={disagree_n} states where 162/167 != BC-4 1-ply, mean dV_bc4={:+.1} cp) ===",
            dv_sum / dn
        );
        println!(
            "  Immediate clears on disagreement: Expert DS={:.3}/mv NDS={:.3}/mv | BC-4 DS={:.3}/mv NDS={:.3}/mv",
            ds_expert_disagree as f64 / dn,
            nds_expert_disagree as f64 / dn,
            ds_bc4_disagree as f64 / dn,
            nds_bc4_disagree as f64 / dn,
        );
        let mut feats: Vec<(usize, f64, f64)> = Vec::new();
        for j in 0..DENSE_DIM {
            let m = diff_sum[j] / dn;
            let var = (diff_sq[j] / dn - m * m).max(0.0);
            let se = (var / dn).sqrt();
            if se > 1e-6 {
                feats.push((j, m, m / se));
            }
        }
        feats.sort_by(|a, b| b.2.abs().partial_cmp(&a.2.abs()).unwrap());
        println!("  Top 15 Systematic Feature Shifts (Expert_162_167 - BC4_1ply):");
        for &(j, m, z) in feats.iter().take(15) {
            println!("    dense[{j:2}] {:<22}: diff={m:+8.3}  (z={z:+6.2})", feat_name(j));
        }
    }

    if m_disagree_n > 0 {
        let mn = m_disagree_n as f64;
        println!(
            "\n=== SO-ISMCTS s=1200 vs POLARIS DISAGREEMENT X-RAY (n={m_disagree_n} states, g<=3_unspawned_states={g_le3_cnt}/{reachable_moves}) ==="
        );
        println!(
            "  Immediate clears on MCTS disagreement: Expert DS={:.3}/mv NDS={:.3}/mv | MCTS DS={:.3}/mv NDS={:.3}/mv",
            m_ds_exp as f64 / mn,
            m_nds_exp as f64 / mn,
            m_ds_mcts as f64 / mn,
            m_nds_mcts as f64 / mn,
        );
        let mut mfeats: Vec<(usize, f64, f64)> = Vec::new();
        for j in 0..DENSE_DIM {
            let m = m_diff_sum[j] / mn;
            let var = (m_diff_sq[j] / mn - m * m).max(0.0);
            let se = (var / mn).sqrt();
            if se > 1e-6 {
                mfeats.push((j, m, m / se));
            }
        }
        mfeats.sort_by(|a, b| b.2.abs().partial_cmp(&a.2.abs()).unwrap());
        println!("  Top 12 Systematic Feature Shifts (Polaris - SO_ISMCTS_s1200):");
        for &(j, m, z) in mfeats.iter().take(12) {
            println!("    dense[{j:2}] {:<22}: diff={m:+8.3}  (z={z:+6.2})", feat_name(j));
        }
    }
}
