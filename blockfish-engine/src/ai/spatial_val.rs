use super::{fast::FastBoard, fast_eval::fast_piece_estimate_ex};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

pub const SPARSE_DIM: usize = 1591;
pub const DENSE_DIM: usize = 90;
pub const SPATIAL_H1: usize = 128;
pub const SPATIAL_H2: usize = 48;

/// Extracts sparse binary indices (`0..SPARSE_DIM`) and dense tactical scalars (`DENSE_DIM`)
/// from a legal observable `FastBoard` state. Returns the number of active sparse indices written
/// into `active_bits`.
#[inline]
pub fn extract_spatial_features(
    board: &FastBoard,
    rem_garbage: u16,
    in_hand: Option<u8>,
    avail_mask: u8,
    active_bits: &mut [u16; SPARSE_DIM],
    dense: &mut [f32; DENSE_DIM],
) -> usize {
    extract_spatial_features_ex(
        board,
        rem_garbage,
        in_hand,
        avail_mask,
        true,
        active_bits,
        dense,
    )
}

#[inline]
pub fn extract_spatial_features_ex(
    board: &FastBoard,
    rem_garbage: u16,
    in_hand: Option<u8>,
    avail_mask: u8,
    compute_pe: bool,
    active_bits: &mut [u16; SPARSE_DIM],
    dense: &mut [f32; DENSE_DIM],
) -> usize {
    dense.fill(0.0);
    let mut n_act = 0usize;

    let col_h = board.col_heights();
    let max_h = *col_h.iter().max().unwrap() as i32;
    let g = board.garbage_rows as usize;
    let n = board.rows as usize;

    let pe_net = if compute_pe {
        let pe = fast_piece_estimate_ex(board, false) as i32;
        let g_off = (g as i32 - 1).max(0);
        (pe - g_off).max(0)
    } else {
        0
    };

    // 1. Absolute 8x10 spatial window above garbage (`0..80`)
    for rel in 0..8usize {
        let r = g + rel;
        if r >= n {
            break;
        }
        let mut bits = board.data[r] & 0x3FF;
        let base = (rel * 10) as u16;
        while bits != 0 {
            let c = bits.trailing_zeros() as u16;
            active_bits[n_act] = base + c;
            n_act += 1;
            bits &= bits - 1;
        }
    }

    let mut stack_h = [0i32; 10];
    let mut stack_h_sq: i32 = 0;
    let mut stack_over2_sq: i32 = 0;
    let mut max_stack_h: i32 = 0;
    let mut min_stack_h: i32 = 99;
    for c in 0..10usize {
        let sh = (col_h[c] as i32 - g as i32).max(0);
        stack_h[c] = sh;
        stack_h_sq += sh * sh;
        if sh > 2 {
            let ex = sh - 2;
            stack_over2_sq += ex * ex;
        }
        if sh > max_stack_h {
            max_stack_h = sh;
        }
        if sh < min_stack_h {
            min_stack_h = sh;
        }
        // 2. Column overflow bits (`80..90`)
        if sh > 8 {
            active_bits[n_act] = (80 + c) as u16;
            n_act += 1;
        }
    }

    let mut stack_cells: i32 = 0;
    let stack_cells_row_g: i32 = if n > g {
        (board.data[g] & 0x3FF).count_ones() as i32
    } else {
        0
    };
    let mut stack_cells_above1: i32 = 0;
    let mut stack_cells_above2: i32 = 0;
    let mut upper_cells: i32 = 0;
    let mut covered_holes: i32 = 0;
    let mut hole_rows: i32 = 0;
    let mut blocks_over_holes: i32 = 0;
    let mut shallow_holes: i32 = 0;
    let mut bottom_covered_holes: i32 = 0;
    let mut row_transitions: i32 = 0;
    let mut col_transitions: i32 = 0;
    let mut near_full_9: i32 = 0;
    let mut near_full_8: i32 = 0;
    let mut even_parity: i32 = 0;
    let mut odd_parity: i32 = 0;

    let mut row_empty_cnt = [0i32; 32];
    let mut row_holes_buf = [0u16; 32];
    let mut above_mask: u16 = 0;
    let mut prev_bits: u16 = 0;

    let mut i = n;
    while i > g {
        i -= 1;
        let bits = board.data[i] & 0x3FF;
        let cnt = bits.count_ones() as i32;
        let rel = i - g;
        stack_cells += cnt;
        if rel >= 1 {
            stack_cells_above1 += cnt;
        }
        if rel >= 2 {
            stack_cells_above2 += cnt;
        }
        upper_cells += (rel as i32) * cnt;
        row_empty_cnt[rel] = 10 - cnt;

        let rholes = (!bits & 0x3FF) & above_mask;
        row_holes_buf[rel] = rholes;
        above_mask |= bits;

        if rholes != 0 {
            let hc = rholes.count_ones() as i32;
            hole_rows += 1;
            covered_holes += hc;
            if n - 1 - i <= 1 {
                shallow_holes += hc;
            }
            if rel == 0 {
                bottom_covered_holes += hc;
            }
        }

        let padded = (bits << 1) | 1 | (1 << 11);
        row_transitions += ((padded ^ (padded >> 1)) & 0x7FF).count_ones() as i32;
        col_transitions += (bits ^ prev_bits).count_ones() as i32;
        prev_bits = bits;

        let e_cols = (bits & 0x155).count_ones() as i32;
        let o_cols = cnt - e_cols;
        if (rel & 1) == 0 {
            even_parity += e_cols;
            odd_parity += o_cols;
        } else {
            even_parity += o_cols;
            odd_parity += e_cols;
        }

        if cnt == 9 {
            near_full_9 += 1;
        } else if cnt == 8 {
            near_full_8 += 1;
        }
    }
    if n > g {
        let g_bits = if g > 0 { board.data[g - 1] & 0x3FF } else { 0x3FF };
        col_transitions += (prev_bits ^ g_bits).count_ones() as i32;
    }

    if hole_rows > 0 {
        let mut below_hole: u16 = 0;
        for r in g..n {
            let bits = board.data[r] & 0x3FF;
            blocks_over_holes += (bits & below_hole).count_ones() as i32;
            below_hole |= row_holes_buf[r - g];
        }
    }

    let mut h1_col: Option<usize> = None;
    let mut h2_col: Option<usize> = None;
    let mut h1_blocks: i32 = 0;
    let mut h1_contig_cover: i32 = 0;
    let mut h1_empty_blocking: i32 = 0;
    let mut h1_height: i32 = 0;
    let mut h2_blocks: i32 = 0;
    let mut h2_contig_cover: i32 = 0;
    let mut h2_empty_blocking: i32 = 0;
    let mut h2_extra_empty: i32 = 0;
    let mut h3_blocks: i32 = 0;
    let mut h3_extra_empty: i32 = 0;
    let mut h4_blocks: i32 = 0;
    let mut req1: usize = 0;
    let mut req2: usize = 0;

    if g >= 1 {
        let c1 = (!board.data[g - 1] & 0x3FF).trailing_zeros() as usize;
        if c1 < 10 {
            h1_col = Some(c1);
            active_bits[n_act] = (90 + c1) as u16;
            n_act += 1;
            let ch = col_h[c1] as usize;
            if ch > g {
                req1 = ch - g;
                h1_height = req1 as i32;
                let mut contig = true;
                for r in g..ch {
                    if (board.data[r] >> c1) & 1 != 0 {
                        h1_blocks += 1;
                        if contig {
                            h1_contig_cover += 1;
                        }
                    } else {
                        contig = false;
                    }
                    h1_empty_blocking += row_empty_cnt[r - g];
                }
            }
        }
    }
    if g >= 2 {
        let c2 = (!board.data[g - 2] & 0x3FF).trailing_zeros() as usize;
        if c2 < 10 {
            h2_col = Some(c2);
            active_bits[n_act] = (100 + c2) as u16;
            n_act += 1;
            let ch = col_h[c2] as usize;
            if ch > g {
                req2 = ch - g;
                let mut contig = true;
                for r in g..ch {
                    if (board.data[r] >> c2) & 1 != 0 {
                        h2_blocks += 1;
                        if contig {
                            h2_contig_cover += 1;
                        }
                    } else {
                        contig = false;
                    }
                    h2_empty_blocking += row_empty_cnt[r - g];
                }
                if req2 > req1 {
                    for rel in req1..req2 {
                        h2_extra_empty += row_empty_cnt[rel];
                    }
                }
            }
        }
    }
    if g >= 3 {
        let c3 = (!board.data[g - 3] & 0x3FF).trailing_zeros() as usize;
        if c3 < 10 {
            active_bits[n_act] = (110 + c3) as u16;
            n_act += 1;
            let ch = col_h[c3] as usize;
            if ch > g {
                let req3 = ch - g;
                for r in g..ch {
                    if (board.data[r] >> c3) & 1 != 0 {
                        h3_blocks += 1;
                    }
                }
                let req12 = req1.max(req2);
                if req3 > req12 {
                    for rel in req12..req3 {
                        h3_extra_empty += row_empty_cnt[rel];
                    }
                }
            }
        }
    }
    if g >= 4 {
        let c4 = (!board.data[g - 4] & 0x3FF).trailing_zeros() as usize;
        if c4 < 10 {
            let ch = col_h[c4] as usize;
            for r in g..ch {
                if (board.data[r] >> c4) & 1 != 0 {
                    h4_blocks += 1;
                }
            }
        }
    }

    // 4. Translation-invariant 5x5 window around h1 (`120..145`) with walls=1
    if let Some(c1) = h1_col {
        for rel in 0..5usize {
            let row_bits = if g + rel < n {
                board.data[g + rel] & 0x3FF
            } else {
                0
            };
            let base = (120 + rel * 5) as u16;
            for dc in 0..5usize {
                let cc = c1 as i32 + (dc as i32 - 2);
                let filled = if cc < 0 || cc >= 10 {
                    true
                } else {
                    ((row_bits >> (cc as usize)) & 1) != 0
                };
                if filled {
                    active_bits[n_act] = base + dc as u16;
                    n_act += 1;
                }
            }
        }
    }

    // 5. Translation-invariant 5x3 window around h2 (`145..160`) with walls=1
    if let Some(c2) = h2_col {
        for rel in 0..5usize {
            let row_bits = if g + rel < n {
                board.data[g + rel] & 0x3FF
            } else {
                0
            };
            let base = (145 + rel * 3) as u16;
            for dc in 0..3usize {
                let cc = c2 as i32 + (dc as i32 - 1);
                let filled = if cc < 0 || cc >= 10 {
                    true
                } else {
                    ((row_bits >> (cc as usize)) & 1) != 0
                };
                if filled {
                    active_bits[n_act] = base + dc as u16;
                    n_act += 1;
                }
            }
        }
    }

    // 6. Relative h1->h2 & edge bits (`160..166`)
    if let Some(c1) = h1_col {
        if c1 == 0 || c1 == 9 {
            active_bits[n_act] = 160;
            n_act += 1;
        }
        if let Some(c2) = h2_col {
            if c2 == 0 || c2 == 9 {
                active_bits[n_act] = 161;
                n_act += 1;
            }
            let d = (c1 as i32 - c2 as i32).abs();
            if d == 1 {
                active_bits[n_act] = 162;
                n_act += 1;
            } else if d == 2 {
                active_bits[n_act] = 163;
                n_act += 1;
            } else {
                active_bits[n_act] = 164;
                n_act += 1;
            }
            if c2 < c1 {
                active_bits[n_act] = 165;
                n_act += 1;
            }
        }
    }

    // 7. Piece in hand (`166..173`) & available bag (`173..180`)
    if let Some(p) = in_hand {
        if (p as usize) < 7 {
            active_bits[n_act] = 166 + p as u16;
            n_act += 1;
        }
    }
    let mut am = avail_mask & 0x7F;
    while am != 0 {
        let p = am.trailing_zeros() as u16;
        active_bits[n_act] = 173 + p;
        n_act += 1;
        am &= am - 1;
    }

    let h1_open = g >= 1 && h1_height == 0;
    let h2_open = g >= 2 && h2_blocks == 0;

    // 8. Regime bits (`180..186`)
    if g == 0 && rem_garbage > 0 {
        active_bits[n_act] = 180;
        n_act += 1;
    }
    if g >= 5 {
        active_bits[n_act] = 181;
        n_act += 1;
    }
    if rem_garbage <= 9 && (rem_garbage as usize) == g {
        active_bits[n_act] = 182;
        n_act += 1;
    }
    if h1_open {
        active_bits[n_act] = 183;
        n_act += 1;
    }
    if h2_open {
        active_bits[n_act] = 184;
        n_act += 1;
    }
    if h1_open && h2_open {
        active_bits[n_act] = 185;
        n_act += 1;
    }

    // Tactical dense features
    let mut cells_to_uncover_h1: i32 = 0;
    let mut cells_to_uncover_h12: i32 = 0;
    let m1 = h1_col.map_or(0u16, |c| 1u16 << c);
    let m12 = m1 | h2_col.map_or(0u16, |c| 1u16 << c);
    if m12 != 0 && n > g {
        for r in g..n {
            let bits = board.data[r] & 0x3FF;
            let emp = row_empty_cnt[r - g];
            if (bits & m1) != 0 {
                cells_to_uncover_h1 += emp;
            }
            if (bits & m12) != 0 {
                cells_to_uncover_h12 += emp;
            }
        }
    }

    let mut bumpiness: i32 = 0;
    let mut sharp_diff: i32 = 0;
    for c in 0..9usize {
        let d = (stack_h[c] - stack_h[c + 1]).abs();
        bumpiness += d;
        if d >= 2 {
            let ex = d - 1;
            sharp_diff += ex * ex;
        }
    }

    let mut i_dep_depth: i32 = 0;
    let mut i_dep_cols: i32 = 0;
    let mut two_well_cnt: i32 = 0;
    let mut h1_narrow_1: i32 = 0;
    let mut h1_narrow_2plus: i32 = 0;

    for c in 0..10usize {
        let left = if c == 0 { 99 } else { stack_h[c - 1] };
        let right = if c == 9 { 99 } else { stack_h[c + 1] };
        let wall_min = left.min(right);
        let well = wall_min - stack_h[c];
        if Some(c) == h1_col && stack_h[c] == 0 {
            if wall_min == 1 {
                h1_narrow_1 = 1;
            } else if wall_min >= 2 {
                h1_narrow_2plus = wall_min - 1;
            }
        } else if well >= 3 {
            i_dep_depth += well - 2;
            i_dep_cols += 1;
        } else if well == 2 {
            two_well_cnt += 1;
        }
    }

    let mut h1_fit_cnt = 0.0f32;
    let mut hand_fits_h1 = 0.0f32;
    let mut bag_fit_frac = 0.0f32;
    if h1_open {
        if let Some(c1) = h1_col {
            let l1 = if c1 == 0 { 99 } else { stack_h[c1 - 1] };
            let r1 = if c1 == 9 { 99 } else { stack_h[c1 + 1] };
            let l2 = if c1 <= 1 { 99 } else { stack_h[c1 - 2] };
            let r2 = if c1 >= 8 { 99 } else { stack_h[c1 + 2] };
            let mut fits: u8 = 1; // I
            if l1 == 0 || r1 == 0 {
                fits |= 1 << 2; // T
            }
            if l1 == 0 {
                fits |= 1 << 3; // S
            }
            if r1 == 0 {
                fits |= 1 << 4; // Z
            }
            if r1 <= 1 || (l1 == 0 && l2 == 0) {
                fits |= 1 << 5; // J
            }
            if l1 <= 1 || (r1 == 0 && r2 == 0) {
                fits |= 1 << 6; // L
            }
            h1_fit_cnt = fits.count_ones() as f32;
            if let Some(p) = in_hand {
                if (p as usize) < 7 && ((fits >> p) & 1) != 0 {
                    hand_fits_h1 = 1.0;
                }
            }
            let denom = avail_mask.count_ones().max(1) as f32;
            bag_fit_frac = (fits & avail_mask).count_ones() as f32 / denom;
        }
    }

    let mut h2_narrow_1 = 0.0f32;
    let mut h2_narrow_2plus = 0.0f32;
    let mut h2_fit_cnt = 0.0f32;
    if h2_open {
        if let Some(c2) = h2_col {
            let l1 = if c2 == 0 { 99 } else { stack_h[c2 - 1] };
            let r1 = if c2 == 9 { 99 } else { stack_h[c2 + 1] };
            let l2 = if c2 <= 1 { 99 } else { stack_h[c2 - 2] };
            let r2 = if c2 >= 8 { 99 } else { stack_h[c2 + 2] };
            let wm = l1.min(r1);
            if wm == 1 {
                h2_narrow_1 = 1.0;
            } else if wm >= 2 {
                h2_narrow_2plus = (wm - 1) as f32;
            }
            let mut fits2: u8 = 1;
            if l1 == 0 || r1 == 0 {
                fits2 |= 1 << 2;
            }
            if l1 == 0 {
                fits2 |= 1 << 3;
            }
            if r1 == 0 {
                fits2 |= 1 << 4;
            }
            if r1 <= 1 || (l1 == 0 && l2 == 0) {
                fits2 |= 1 << 5;
            }
            if l1 <= 1 || (r1 == 0 && r2 == 0) {
                fits2 |= 1 << 6;
            }
            h2_fit_cnt = fits2.count_ones() as f32;
        }
    }

    let has_o_avail = in_hand == Some(1) || (avail_mask & 2) != 0;
    let mut clean_o_spots = 0i32;
    let mut total_o_spots = 0i32;
    for c in 0..9usize {
        if stack_h[c] == stack_h[c + 1] {
            if Some(c) != h1_col && Some(c + 1) != h1_col {
                total_o_spots += 1;
            }
            if stack_h[c] <= 4
                && Some(c) != h1_col
                && Some(c + 1) != h1_col
                && (g < 2 || h2_blocks > 0 || (Some(c) != h2_col && Some(c + 1) != h2_col))
            {
                clean_o_spots += 1;
            }
        }
    }

    let (row_g_9_aligned, row_g_8_aligned, row_g_clearable_with_h1) = if g >= 1 && n > g {
        if let Some(c1) = h1_col {
            let rg = board.data[g] & 0x3FF;
            let cnt = rg.count_ones();
            let empty_at_c1 = ((rg >> c1) & 1) == 0;
            (
                if empty_at_c1 && cnt == 9 { 1.0 } else { 0.0 },
                if empty_at_c1 && cnt == 8 { 1.0 } else { 0.0 },
                if h1_open && empty_at_c1 && cnt >= 7 { 1.0 } else { 0.0 },
            )
        } else {
            (0.0, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut adj_mask: u16 = 0;
    if let Some(c1) = h1_col {
        adj_mask |= 1u16 << c1;
        if c1 > 0 {
            adj_mask |= 1u16 << (c1 - 1);
        }
        if c1 + 1 < 10 {
            adj_mask |= 1u16 << (c1 + 1);
        }
    }
    if let Some(c2) = h2_col {
        adj_mask |= 1u16 << c2;
    }
    let mut h12_adj_overhangs: i32 = 0;
    let mut clean_skim_rows: i32 = 0;
    if n > g {
        let mut below_h: u16 = 0;
        for r in g..n {
            let rel = r - g;
            let rh = row_holes_buf[rel];
            if rh != 0 && adj_mask != 0 {
                h12_adj_overhangs += (rh & adj_mask).count_ones() as i32;
            }
            if row_empty_cnt[rel] <= 2 && below_h == 0 {
                clean_skim_rows += 1;
            }
            below_h |= rh;
        }
    }

    let mut pillars_2plus: i32 = 0;
    for c in 0..10usize {
        let dl = if c == 0 { 99 } else { stack_h[c] - stack_h[c - 1] };
        let dr = if c == 9 { 99 } else { stack_h[c] - stack_h[c + 1] };
        if dl >= 2 && dr >= 2 {
            pillars_2plus += 1;
        }
    }

    let max_cliff_around_h1: i32 = if let Some(c1) = h1_col {
        let ch = stack_h[c1];
        let dl = if c1 > 0 { (stack_h[c1 - 1] - ch).max(0) } else { 0 };
        let dr = if c1 + 1 < 10 { (stack_h[c1 + 1] - ch).max(0) } else { 0 };
        dl.max(dr)
    } else {
        0
    };

    let ex13 = (max_h - 13).max(0);
    dense[0] = rem_garbage as f32;
    dense[1] = g as f32;
    dense[2] = pe_net as f32;
    dense[3] = stack_cells as f32;
    dense[4] = stack_cells_row_g as f32;
    dense[5] = stack_cells_above1 as f32;
    dense[6] = stack_cells_above2 as f32;
    dense[7] = upper_cells as f32;
    for c in 0..10 {
        dense[8 + c] = stack_h[c] as f32;
    }
    dense[18] = max_stack_h as f32;
    dense[19] = min_stack_h as f32;
    dense[20] = stack_h_sq as f32;
    dense[21] = stack_over2_sq as f32;
    dense[22] = (ex13 * ex13) as f32;
    dense[23] = covered_holes as f32;
    dense[24] = hole_rows as f32;
    dense[25] = blocks_over_holes as f32;
    dense[26] = shallow_holes as f32;
    dense[27] = bottom_covered_holes as f32;
    dense[28] = h1_blocks as f32;
    dense[29] = h1_height as f32;
    dense[30] = h1_empty_blocking as f32;
    dense[31] = h1_narrow_1 as f32;
    dense[32] = h1_narrow_2plus as f32;
    dense[33] = h1_fit_cnt;
    dense[34] = hand_fits_h1;
    dense[35] = bag_fit_frac;
    dense[36] = h2_blocks as f32;
    dense[37] = h2_empty_blocking as f32;
    dense[38] = h2_extra_empty as f32;
    dense[39] = h2_narrow_1;
    dense[40] = h2_narrow_2plus;
    dense[41] = h2_fit_cnt;
    dense[42] = h3_blocks as f32;
    dense[43] = h3_extra_empty as f32;
    dense[44] = h4_blocks as f32;
    dense[45] = cells_to_uncover_h1 as f32;
    dense[46] = cells_to_uncover_h12 as f32;
    dense[47] = bumpiness as f32;
    dense[48] = sharp_diff as f32;
    dense[49] = row_transitions as f32;
    dense[50] = col_transitions as f32;
    dense[51] = i_dep_depth as f32;
    dense[52] = i_dep_cols as f32;
    dense[53] = two_well_cnt as f32;
    dense[54] = clean_o_spots.min(3) as f32;
    dense[55] = total_o_spots.min(4) as f32;
    dense[56] = near_full_9 as f32;
    dense[57] = near_full_8 as f32;
    dense[58] = row_g_9_aligned;
    dense[59] = row_g_8_aligned;
    dense[60] = row_g_clearable_with_h1;
    dense[61] = clean_skim_rows as f32;
    dense[62] = (even_parity - odd_parity).abs() as f32;
    dense[63] = pillars_2plus as f32;
    dense[64] = h12_adj_overhangs as f32;
    dense[65] = max_cliff_around_h1 as f32;
    dense[66] = if has_o_avail && clean_o_spots == 0 && total_o_spots <= 1 { 1.0 } else { 0.0 };
    dense[67] = avail_mask.count_ones() as f32;
    let has_i_avail = in_hand == Some(0) || (avail_mask & 1) != 0;
    let no_i_when_i_only = if h1_narrow_2plus > 0 && !has_i_avail { 1.0 } else { 0.0 };
    let i_dep_cols_no_i = if !has_i_avail { i_dep_cols as f32 } else { 0.0 };
    let h2_blocked_row_g = if n > g {
        h2_col.map_or(0.0, |c2| if ((board.data[g] >> c2) & 1) != 0 { 1.0 } else { 0.0 })
    } else {
        0.0
    };
    let h2_only_row_g_blocked = if g >= 2 && h2_blocks == 1 && h2_blocked_row_g > 0.5 { 1.0 } else { 0.0 };
    let h1_ds_clears_rg_open_h2 = if row_g_9_aligned > 0.5 && h2_open { 1.0 } else { 0.0 };

    dense[68] = no_i_when_i_only;
    dense[69] = i_dep_cols_no_i;
    dense[70] = h2_only_row_g_blocked;
    dense[71] = h1_ds_clears_rg_open_h2;
    dense[72] = h1_contig_cover as f32;
    dense[73] = h2_contig_cover as f32;

    // --- SPATIAL_VAL_V4 Sparse Features (186..330) ---
    // 9. Adjacent column height diffs dh[c] = (stack_h[c+1] - stack_h[c]).clamp(-3, 3) (`186..249`, 9*7=63 bits)
    let mut flat_pairs_cnt: i32 = 0;
    for c in 0..9usize {
        let diff = stack_h[c + 1] - stack_h[c];
        if diff == 0 {
            flat_pairs_cnt += 1;
        }
        let bucket = (diff.clamp(-3, 3) + 3) as u16;
        active_bits[n_act] = (186 + c * 7) as u16 + bucket;
        n_act += 1;
    }

    // 10. Exact h1 3-column contour (`249..265`, 4*4=16 bits) when h1_open
    if h1_open {
        if let Some(c1) = h1_col {
            let dl = if c1 == 0 { 3 } else { stack_h[c1 - 1].clamp(0, 3) } as u16;
            let dr = if c1 == 9 { 3 } else { stack_h[c1 + 1].clamp(0, 3) } as u16;
            active_bits[n_act] = 249 + dl * 4 + dr;
            n_act += 1;
        }
    }

    // 11. Exact h2 3-column contour (`265..281`, 4*4=16 bits) when h2_open
    if h2_open {
        if let Some(c2) = h2_col {
            let dl = if c2 == 0 { 3 } else { stack_h[c2 - 1].clamp(0, 3) } as u16;
            let dr = if c2 == 9 { 3 } else { stack_h[c2 + 1].clamp(0, 3) } as u16;
            active_bits[n_act] = 265 + dl * 4 + dr;
            n_act += 1;
        }
    }

    // 12. Nonlinear cover & hole threshold buckets (`281..297`, 16 bits)
    if g >= 1 {
        let b = (h1_blocks.clamp(0, 3)) as u16;
        active_bits[n_act] = 281 + b;
        n_act += 1;
    }
    if g >= 2 {
        let b = (h2_blocks.clamp(0, 3)) as u16;
        active_bits[n_act] = 285 + b;
        n_act += 1;
    }
    if g >= 3 {
        let b = (h3_blocks.clamp(0, 3)) as u16;
        active_bits[n_act] = 289 + b;
        n_act += 1;
    }
    {
        let b = (covered_holes.clamp(0, 3)) as u16;
        active_bits[n_act] = 293 + b;
        n_act += 1;
    }

    // 13. h1/h2 interaction, row_g skim-to-uncover-h1, and hand tactical bits (`297..313`, 16 bits)
    if h1_open && g >= 2 && h2_blocks == 1 {
        active_bits[n_act] = 297;
        n_act += 1;
    }
    if h1_open && g >= 2 && h2_blocks >= 2 {
        active_bits[n_act] = 298;
        n_act += 1;
    }
    if g >= 2 && h1_blocks == 1 && h2_open {
        active_bits[n_act] = 299;
        n_act += 1;
    }
    let rg_clean = n > g && row_holes_buf[0] == 0;
    let rg_emp = if n > g { row_empty_cnt[0] } else { 10 };
    if g >= 1 && h1_blocks == 1 && rg_clean {
        if rg_emp == 1 {
            active_bits[n_act] = 300;
            n_act += 1;
        } else if rg_emp == 2 {
            active_bits[n_act] = 301;
            n_act += 1;
            let emp_mask = !board.data[g] & 0x3FF;
            if (emp_mask & (emp_mask >> 1)) != 0 {
                active_bits[n_act] = 303;
                n_act += 1;
            }
        } else if rg_emp == 3 {
            active_bits[n_act] = 302;
            n_act += 1;
        }
    }
    if h1_open && h2_open {
        if let (Some(c1), Some(c2)) = (h1_col, h2_col) {
            if (c1 as i32 - c2 as i32).abs() == 1 {
                active_bits[n_act] = 304;
                n_act += 1;
            } else {
                active_bits[n_act] = 305;
                n_act += 1;
            }
        }
    }
    if g >= 1 && h1_blocks >= 1 && h1_contig_cover == 0 {
        active_bits[n_act] = 306;
        n_act += 1;
    }
    if g >= 1 && h1_blocks >= 1 && n > g && row_holes_buf[0] != 0 {
        active_bits[n_act] = 307;
        n_act += 1;
    }
    if h1_open && hand_fits_h1 > 0.5 && h2_open {
        active_bits[n_act] = 308;
        n_act += 1;
    }
    if h1_open && hand_fits_h1 == 0.0 {
        active_bits[n_act] = 309;
        n_act += 1;
    }
    if in_hand == Some(0) && (h1_narrow_2plus > 0 || h2_narrow_2plus > 0.5 || i_dep_cols > 0) {
        active_bits[n_act] = 310;
        n_act += 1;
    }
    if in_hand == Some(1) {
        if clean_o_spots == 0 {
            active_bits[n_act] = 311;
            n_act += 1;
        } else {
            active_bits[n_act] = 312;
            n_act += 1;
        }
    }

    // 14. Piece-in-hand x (h1_open / h1_covered) interactions (`313..327`, 14 bits)
    if let Some(p) = in_hand {
        if (p as usize) < 7 {
            if h1_open {
                active_bits[n_act] = 313 + p as u16;
            } else {
                active_bits[n_act] = 320 + p as u16;
            }
            n_act += 1;
        }
    }

    // 15. Stack height regime bits (`327..330`, 3 bits)
    if max_stack_h <= 2 {
        active_bits[n_act] = 327;
        n_act += 1;
    } else if max_stack_h >= 6 {
        active_bits[n_act] = 328;
        n_act += 1;
        if max_stack_h >= 9 {
            active_bits[n_act] = 329;
            n_act += 1;
        }
    }

    // --- SPATIAL_VAL_V4 Dense Features (74..82) ---
    let row_g_empty_when_h1_cov = if g >= 1 && h1_blocks > 0 && n > g {
        row_empty_cnt[0] as f32
    } else {
        0.0
    };
    let row_g1_empty_when_h1_cov2 = if g >= 1 && h1_blocks >= 2 && n > g + 1 {
        row_empty_cnt[1] as f32
    } else {
        0.0
    };
    let (h1_left_h, h1_right_h) = if let Some(c1) = h1_col {
        (
            if c1 > 0 { stack_h[c1 - 1] as f32 } else { 0.0 },
            if c1 < 9 { stack_h[c1 + 1] as f32 } else { 0.0 },
        )
    } else {
        (0.0, 0.0)
    };
    let (h2_left_h, h2_right_h) = if let Some(c2) = h2_col {
        (
            if c2 > 0 { stack_h[c2 - 1] as f32 } else { 0.0 },
            if c2 < 9 { stack_h[c2 + 1] as f32 } else { 0.0 },
        )
    } else {
        (0.0, 0.0)
    };
    let mut well_sum_non_h1: i32 = 0;
    for c in 0..10usize {
        if Some(c) == h1_col {
            continue;
        }
        let left = if c == 0 { 99 } else { stack_h[c - 1] };
        let right = if c == 9 { 99 } else { stack_h[c + 1] };
        let well = left.min(right) - stack_h[c];
        if well >= 2 {
            well_sum_non_h1 += well - 1;
        }
    }

    dense[74] = row_g_empty_when_h1_cov;
    dense[75] = row_g1_empty_when_h1_cov2;
    dense[76] = h1_left_h;
    dense[77] = h1_right_h;
    dense[78] = h2_left_h;
    dense[79] = h2_right_h;
    dense[80] = well_sum_non_h1 as f32;
    dense[81] = flat_pairs_cnt as f32;

    // --- SPATIAL_VAL_V5 Features (Sparse 330..374, Dense 82..90) ---
    // Exact h1 clean-fit (clearing h1 without dropping blocks onto open h2)
    let mut h1_clean_fit_cnt = 0.0f32;
    let mut hand_clean_fits_h1 = 0.0f32;
    let mut bag_clean_fit_frac = 0.0f32;
    let mut h1_above_h2_cover_risk = 0.0f32;
    if h1_open {
        if let Some(c1) = h1_col {
            let l1 = if c1 == 0 { 99 } else { stack_h[c1 - 1] };
            let r1 = if c1 == 9 { 99 } else { stack_h[c1 + 1] };
            let l2 = if c1 <= 1 { 99 } else { stack_h[c1 - 2] };
            let r2 = if c1 >= 8 { 99 } else { stack_h[c1 + 2] };
            let c2_avoid: Option<usize> = if h2_open { h2_col } else { None };
            let avoid = |col: usize| -> bool { c2_avoid == Some(col) };
            let mut clean_fits: u8 = 1; // I vertical only touches c1
            // T
            if (l1 == 0 && c1 > 0 && !avoid(c1 - 1)) || (r1 == 0 && c1 < 9 && !avoid(c1 + 1)) {
                clean_fits |= 1 << 2;
            }
            // S
            if (l1 == 0 && c1 > 0 && !avoid(c1 - 1))
                || (r1 == 0 && c1 + 2 < 10 && !avoid(c1 + 1) && !avoid(c1 + 2))
            {
                clean_fits |= 1 << 3;
            }
            // Z
            if (r1 == 0 && c1 < 9 && !avoid(c1 + 1))
                || (l1 == 0 && c1 >= 2 && !avoid(c1 - 1) && !avoid(c1 - 2))
            {
                clean_fits |= 1 << 4;
            }
            // J
            if (r1 <= 1 && c1 < 9 && !avoid(c1 + 1))
                || (l1 == 0 && l2 == 0 && c1 >= 2 && !avoid(c1 - 1) && !avoid(c1 - 2))
            {
                clean_fits |= 1 << 5;
            }
            // L
            if (l1 <= 1 && c1 > 0 && !avoid(c1 - 1))
                || (r1 == 0 && r2 == 0 && c1 + 2 < 10 && !avoid(c1 + 1) && !avoid(c1 + 2))
            {
                clean_fits |= 1 << 6;
            }
            h1_clean_fit_cnt = clean_fits.count_ones() as f32;
            if let Some(p) = in_hand {
                if (p as usize) < 7 && ((clean_fits >> p) & 1) != 0 {
                    hand_clean_fits_h1 = 1.0;
                }
            }
            let denom = avail_mask.count_ones().max(1) as f32;
            bag_clean_fit_frac = (clean_fits & avail_mask).count_ones() as f32 / denom;

            if let Some(c2) = c2_avoid {
                if (c1 as i32 - c2 as i32).abs() <= 2 && stack_h[c2] == 0 {
                    h1_above_h2_cover_risk = 1.0;
                }
                if h1_clean_fit_cnt <= 1.5 {
                    active_bits[n_act] = 330;
                    n_act += 1;
                } else if h1_clean_fit_cnt <= 2.5 {
                    active_bits[n_act] = 331;
                    n_act += 1;
                } else {
                    active_bits[n_act] = 332;
                    n_act += 1;
                }
                if hand_clean_fits_h1 > 0.5 {
                    active_bits[n_act] = 333;
                    n_act += 1;
                } else if hand_fits_h1 > 0.5 {
                    active_bits[n_act] = 334;
                    n_act += 1;
                }
            }

            // Outer 5-col contour around h1 (`338..348`, 10 bits)
            let d_l2 = if c1 >= 2 {
                (stack_h[c1 - 2] - stack_h[c1 - 1]).clamp(-2, 2) + 2
            } else {
                4
            } as u16;
            active_bits[n_act] = 338 + d_l2;
            n_act += 1;
            let d_r2 = if c1 + 2 < 10 {
                (stack_h[c1 + 2] - stack_h[c1 + 1]).clamp(-2, 2) + 2
            } else {
                4
            } as u16;
            active_bits[n_act] = 343 + d_r2;
            n_act += 1;
        }
    }
    if h1_narrow_1 > 0 && hand_fits_h1 == 0.0 {
        active_bits[n_act] = 335;
        n_act += 1;
    }
    if h1_narrow_2plus > 0 && !has_i_avail {
        active_bits[n_act] = 336;
        n_act += 1;
    }
    if h2_narrow_2plus > 0.5 && !has_i_avail {
        active_bits[n_act] = 337;
        n_act += 1;
    }

    // Outer 5-col contour around h2 (`348..358`, 10 bits)
    if h2_open {
        if let Some(c2) = h2_col {
            let d_l2 = if c2 >= 2 {
                (stack_h[c2 - 2] - stack_h[c2 - 1]).clamp(-2, 2) + 2
            } else {
                4
            } as u16;
            active_bits[n_act] = 348 + d_l2;
            n_act += 1;
            let d_r2 = if c2 + 2 < 10 {
                (stack_h[c2 + 2] - stack_h[c2 + 1]).clamp(-2, 2) + 2
            } else {
                4
            } as u16;
            active_bits[n_act] = 353 + d_r2;
            n_act += 1;
        }
    }

    // Skim, I-dep, stack-mass, and garbage-height regime bits (`358..374`, 16 bits)
    active_bits[n_act] = 358 + (near_full_9.clamp(0, 2) as u16);
    n_act += 1;
    if clean_skim_rows >= 1 {
        active_bits[n_act] = 361;
        n_act += 1;
    }
    active_bits[n_act] = 362 + (i_dep_cols.clamp(0, 2) as u16);
    n_act += 1;
    if pillars_2plus >= 1 {
        active_bits[n_act] = 365;
        n_act += 1;
    }
    let sc_bucket: u16 = if stack_cells <= 8 {
        0
    } else if stack_cells <= 16 {
        1
    } else if stack_cells <= 24 {
        2
    } else {
        3
    };
    active_bits[n_act] = 366 + sc_bucket;
    n_act += 1;
    if g == 4 {
        active_bits[n_act] = 370;
        n_act += 1;
    } else if g == 5 || g == 6 {
        active_bits[n_act] = 371;
        n_act += 1;
    } else if g == 7 || g == 8 {
        active_bits[n_act] = 372;
        n_act += 1;
    } else if g >= 9 {
        active_bits[n_act] = 373;
        n_act += 1;
    }

    let row_g_2emp_adj = if rg_clean && rg_emp == 2 {
        let emp_mask = !board.data[g] & 0x3FF;
        if (emp_mask & (emp_mask >> 1)) != 0 { 1.0 } else { 0.0 }
    } else {
        0.0
    };
    let mut top_empty_cols: i32 = 0;
    for c in 0..10usize {
        if stack_h[c] == 0 && Some(c) != h1_col {
            top_empty_cols += 1;
        }
    }

    dense[82] = h1_clean_fit_cnt;
    dense[83] = hand_clean_fits_h1;
    dense[84] = bag_clean_fit_frac;
    dense[85] = (h1_fit_cnt - h1_clean_fit_cnt).max(0.0);
    dense[86] = row_g_2emp_adj;
    dense[87] = h1_above_h2_cover_risk;
    dense[88] = (max_stack_h - min_stack_h).max(0) as f32;
    dense[89] = top_empty_cols as f32;

    // --- SPATIAL_VAL_V6 Exact 2D Pattern Features (Sparse 374..1591) ---
    // 16. Exact 3x3 2D bitmask around h1 (`374..886`, 512 patterns, walls=1)
    if let Some(c1) = h1_col {
        let mut pat: u16 = 0;
        let mut shift = 0u16;
        for rel in 0..3usize {
            let row_bits = if g + rel < n { board.data[g + rel] & 0x3FF } else { 0 };
            for dc in 0..3usize {
                let cc = c1 as i32 + (dc as i32 - 1);
                let filled = if cc < 0 || cc >= 10 {
                    true
                } else {
                    ((row_bits >> (cc as usize)) & 1) != 0
                };
                if filled {
                    pat |= 1u16 << shift;
                }
                shift += 1;
            }
        }
        active_bits[n_act] = 374 + pat;
        n_act += 1;
    }

    // 17. Exact 3x3 2D bitmask around h2 (`886..1398`, 512 patterns, walls=1)
    if let Some(c2) = h2_col {
        let mut pat: u16 = 0;
        let mut shift = 0u16;
        for rel in 0..3usize {
            let row_bits = if g + rel < n { board.data[g + rel] & 0x3FF } else { 0 };
            for dc in 0..3usize {
                let cc = c2 as i32 + (dc as i32 - 1);
                let filled = if cc < 0 || cc >= 10 {
                    true
                } else {
                    ((row_bits >> (cc as usize)) & 1) != 0
                };
                if filled {
                    pat |= 1u16 << shift;
                }
                shift += 1;
            }
        }
        active_bits[n_act] = 886 + pat;
        n_act += 1;
    }

    // 18. Translation-invariant 3-col surface contour (dh[c], dh[c+1]) (`1398..1447`, 49 patterns, deduplicated)
    let mut seen_3col: u64 = 0;
    for c in 0..8usize {
        let d0 = ((stack_h[c + 1] - stack_h[c]).clamp(-3, 3) + 3) as usize;
        let d1 = ((stack_h[c + 2] - stack_h[c + 1]).clamp(-3, 3) + 3) as usize;
        let p = d0 * 7 + d1;
        let bit = 1u64 << p;
        if (seen_3col & bit) == 0 {
            seen_3col |= bit;
            active_bits[n_act] = 1398 + p as u16;
            n_act += 1;
        }
    }

    // 19. Exact 5-col h1 contour pattern (`1447..1591`, 144 patterns) when h1_open
    if h1_open {
        if let Some(c1) = h1_col {
            let dl1 = if c1 == 0 { 3 } else { stack_h[c1 - 1].clamp(0, 3) } as u16;
            let dr1 = if c1 == 9 { 3 } else { stack_h[c1 + 1].clamp(0, 3) } as u16;
            let dl2 = if c1 >= 2 {
                ((stack_h[c1 - 2] - stack_h[c1 - 1]).clamp(-1, 1) + 1) as u16
            } else {
                2
            };
            let dr2 = if c1 + 2 < 10 {
                ((stack_h[c1 + 2] - stack_h[c1 + 1]).clamp(-1, 1) + 1) as u16
            } else {
                2
            };
            active_bits[n_act] = 1447 + (dl2 * 3 + dr2) * 16 + dl1 * 4 + dr1;
            n_act += 1;
        }
    }

    n_act
}

/// Fast NNUE-style spatial + tactical value network with linear skip connection:
/// `(Sparse(186) + Dense(74)) -> H1(64, ReLU) -> H2(32, ReLU) -> 1 + Linear(Sparse + Dense)`.
/// Output is predicted expected remaining pieces until finishing all garbage (lower is better).
#[derive(Clone, Debug)]
pub struct SpatialValueModel {
    pub dense_mean: [f32; DENSE_DIM],
    pub dense_inv_std: [f32; DENSE_DIM],
    pub lin_bias: f32,
    pub lin_sparse: [f32; SPARSE_DIM],
    pub lin_dense: [f32; DENSE_DIM],
    pub b1: [f32; SPATIAL_H1],
    pub w_sparse: Box<[[f32; SPATIAL_H1]; SPARSE_DIM]>,
    pub w_dense: Box<[[f32; SPATIAL_H1]; DENSE_DIM]>,
    pub b2: [f32; SPATIAL_H2],
    pub w2: Box<[[f32; SPATIAL_H2]; SPATIAL_H1]>,
    pub b3: f32,
    pub w3: [f32; SPATIAL_H2],
    // Pre-folded inference parameters (mean/inv_std folded into dense weights & biases)
    pub fast_lin_bias: f32,
    pub fast_lin_dense: [f32; DENSE_DIM],
    pub fast_b1: [f32; SPATIAL_H1],
    pub fast_w_dense: Box<[[f32; SPATIAL_H1]; DENSE_DIM]>,
    pub fast_min_d: [f32; DENSE_DIM],
    pub fast_max_d: [f32; DENSE_DIM],
    pub fast_sparse_active: [bool; SPARSE_DIM],
    pub fast_dense_active: [bool; DENSE_DIM],
    pub has_mlp: bool,
    pub needs_pe: bool,
    pub fast_ready: bool,
    pub active_h1: usize,
    pub active_h2: usize,
    // L1-resident LUTs for zero-allocation fast linear pre-filter evaluation
    pub fast_row_lut: Box<[[f32; 1024]; 8]>,
    pub fast_h1_win5_lut: [[f32; 32]; 5],
    pub fast_h2_win3_lut: [[f32; 8]; 5],
    pub fast_avail_lut: [f32; 128],
}

impl Default for SpatialValueModel {
    fn default() -> Self {
        Self {
            dense_mean: [0.0; DENSE_DIM],
            dense_inv_std: [1.0; DENSE_DIM],
            lin_bias: 0.0,
            lin_sparse: [0.0; SPARSE_DIM],
            lin_dense: [0.0; DENSE_DIM],
            b1: [0.0; SPATIAL_H1],
            w_sparse: Box::new([[0.0; SPATIAL_H1]; SPARSE_DIM]),
            w_dense: Box::new([[0.0; SPATIAL_H1]; DENSE_DIM]),
            b2: [0.0; SPATIAL_H2],
            w2: Box::new([[0.0; SPATIAL_H2]; SPATIAL_H1]),
            b3: 0.0,
            w3: [0.0; SPATIAL_H2],
            fast_lin_bias: 0.0,
            fast_lin_dense: [0.0; DENSE_DIM],
            fast_b1: [0.0; SPATIAL_H1],
            fast_w_dense: Box::new([[0.0; SPATIAL_H1]; DENSE_DIM]),
            fast_min_d: [0.0; DENSE_DIM],
            fast_max_d: [0.0; DENSE_DIM],
            fast_sparse_active: [false; SPARSE_DIM],
            fast_dense_active: [false; DENSE_DIM],
            has_mlp: true,
            needs_pe: true,
            fast_ready: false,
            active_h1: SPATIAL_H1,
            active_h2: SPATIAL_H2,
            fast_row_lut: Box::new([[0.0; 1024]; 8]),
            fast_h1_win5_lut: [[0.0; 32]; 5],
            fast_h2_win3_lut: [[0.0; 8]; 5],
            fast_avail_lut: [0.0; 128],
        }
    }
}

impl SpatialValueModel {
    pub fn prepare_fast(&mut self) {
        let mut lb = self.lin_bias;
        for j in 0..DENSE_DIM {
            let fl = self.lin_dense[j] * self.dense_inv_std[j];
            self.fast_lin_dense[j] = fl;
            lb -= fl * self.dense_mean[j];
        }
        self.fast_lin_bias = lb;

        // Build L1-resident LUTs for zero-allocation linear pre-filter evaluation
        for rel in 0..8usize {
            let base = rel * 10;
            for mask in 0..1024usize {
                let mut s = 0.0f32;
                let mut m = mask;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    s += self.lin_sparse[base + c];
                    m &= m - 1;
                }
                self.fast_row_lut[rel][mask] = s;
            }
        }
        for rel in 0..5usize {
            let base = 120 + rel * 5;
            for mask in 0..32usize {
                let mut s = 0.0f32;
                for dc in 0..5usize {
                    if ((mask >> dc) & 1) != 0 {
                        s += self.lin_sparse[base + dc];
                    }
                }
                self.fast_h1_win5_lut[rel][mask] = s;
            }
        }
        for rel in 0..5usize {
            let base = 145 + rel * 3;
            for mask in 0..8usize {
                let mut s = 0.0f32;
                for dc in 0..3usize {
                    if ((mask >> dc) & 1) != 0 {
                        s += self.lin_sparse[base + dc];
                    }
                }
                self.fast_h2_win3_lut[rel][mask] = s;
            }
        }
        for mask in 0..128usize {
            let mut s = 0.0f32;
            let mut m = mask;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                s += self.lin_sparse[173 + p];
                m &= m - 1;
            }
            self.fast_avail_lut[mask] = s;
        }

        for h in 0..SPATIAL_H1 {
            self.fast_b1[h] = self.b1[h];
        }
        for i in 0..SPARSE_DIM {
            self.fast_sparse_active[i] = self.w_sparse[i].iter().any(|&w| w != 0.0);
        }
        for j in 0..DENSE_DIM {
            let inv = self.dense_inv_std[j];
            let m = self.dense_mean[j];
            if inv > 1e-6 {
                let half_span = 3.0 / inv;
                self.fast_min_d[j] = m - half_span;
                self.fast_max_d[j] = m + half_span;
            } else {
                self.fast_min_d[j] = m;
                self.fast_max_d[j] = m;
            }
            let mut active = false;
            for h in 0..SPATIAL_H1 {
                let w = self.w_dense[j][h];
                if w != 0.0 {
                    active = true;
                }
                let fw = w * inv;
                self.fast_w_dense[j][h] = fw;
                self.fast_b1[h] -= fw * m;
            }
            self.fast_dense_active[j] = active;
        }
        self.has_mlp = self.b3 != 0.0 || self.w3.iter().any(|&w| w != 0.0);
        self.needs_pe = self.lin_dense[2] != 0.0 || (self.has_mlp && self.fast_dense_active[2]);
        let mut ah1 = 0usize;
        for h in 0..SPATIAL_H1 {
            if self.fast_b1[h] != 0.0
                || self.w2[h].iter().any(|&w| w != 0.0)
                || self.w_sparse.iter().any(|r| r[h] != 0.0)
                || self.fast_w_dense.iter().any(|r| r[h] != 0.0)
            {
                ah1 = h + 1;
            }
        }
        let mut ah2 = 0usize;
        for k in 0..SPATIAL_H2 {
            if self.w3[k] != 0.0 {
                ah2 = k + 1;
            }
        }
        self.active_h1 = ah1;
        self.active_h2 = ah2;
        self.fast_ready = true;
    }

    #[inline]
    pub fn predict_extracted(
        &self,
        active_bits: &[u16],
        dense: &[f32; DENSE_DIM],
    ) -> f32 {
        if self.fast_ready && !self.has_mlp {
            return self.predict_linear_extracted(active_bits, dense);
        }
        let ah1 = if self.fast_ready { self.active_h1 } else { SPATIAL_H1 };
        let ah2 = if self.fast_ready { self.active_h2 } else { SPATIAL_H2 };
        let mut lin = if self.fast_ready { self.fast_lin_bias } else { self.lin_bias };
        let mut h1 = if self.fast_ready { self.fast_b1 } else { self.b1 };

        if self.fast_ready {
            for &bit in active_bits {
                let idx = bit as usize;
                lin += self.lin_sparse[idx];
                if self.fast_sparse_active[idx] {
                    let row = &self.w_sparse[idx][..ah1];
                    for h in 0..ah1 {
                        h1[h] += row[h];
                    }
                }
            }
        } else {
            for &bit in active_bits {
                let idx = bit as usize;
                lin += self.lin_sparse[idx];
                let row = &self.w_sparse[idx];
                for h in 0..SPATIAL_H1 {
                    h1[h] += row[h];
                }
            }
        }

        if self.fast_ready {
            for j in 0..DENSE_DIM {
                let x = dense[j];
                if x != 0.0 {
                    lin += self.fast_lin_dense[j] * x;
                }
                if self.fast_dense_active[j] {
                    let xm = x.clamp(self.fast_min_d[j], self.fast_max_d[j]);
                    if xm != 0.0 {
                        let row = &self.fast_w_dense[j][..ah1];
                        for h in 0..ah1 {
                            h1[h] += xm * row[h];
                        }
                    }
                }
            }
        } else {
            for j in 0..DENSE_DIM {
                let z = (dense[j] - self.dense_mean[j]) * self.dense_inv_std[j];
                lin += self.lin_dense[j] * z;
                let zm = z.clamp(-3.0, 3.0);
                if zm != 0.0 {
                    let row = &self.w_dense[j];
                    for h in 0..SPATIAL_H1 {
                        h1[h] += zm * row[h];
                    }
                }
            }
        }

        let mut h2 = self.b2;
        for i in 0..ah1 {
            let a1 = h1[i];
            if a1 > 0.0 {
                let c1 = a1.min(6.0);
                let row = &self.w2[i][..ah2];
                for k in 0..ah2 {
                    h2[k] += c1 * row[k];
                }
            }
        }

        let mut mlp = self.b3;
        for k in 0..ah2 {
            let a2 = h2[k];
            if a2 > 0.0 {
                mlp += a2.min(6.0) * self.w3[k];
            }
        }
        let mlp_sat = mlp / (1.0 + mlp.abs() / 5.0);
        lin + mlp_sat
    }

    #[inline]
    pub fn predict_linear_extracted(
        &self,
        active_bits: &[u16],
        dense: &[f32; DENSE_DIM],
    ) -> f32 {
        let mut lin = if self.fast_ready { self.fast_lin_bias } else { self.lin_bias };
        for &bit in active_bits {
            lin += self.lin_sparse[bit as usize];
        }
        if self.fast_ready {
            for j in 0..DENSE_DIM {
                let x = dense[j];
                if x != 0.0 {
                    lin += self.fast_lin_dense[j] * x;
                }
            }
        } else {
            for j in 0..DENSE_DIM {
                let z = (dense[j] - self.dense_mean[j]) * self.dense_inv_std[j];
                lin += self.lin_dense[j] * z;
            }
        }
        lin
    }

    #[inline]
    pub fn evaluate_board_with_bag(
        &self,
        board: &FastBoard,
        rem_garbage: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
    ) -> i64 {
        let col_h = board.col_heights();
        let max_h = *col_h.iter().max().unwrap() as i64;
        let center_max_h = col_h[3..=6].iter().copied().max().unwrap() as i64;
        if max_h >= 20 || center_max_h >= 19 {
            return 5_000_000 + max_h * 10_000 + center_max_h * 10_000;
        }
        if rem_garbage == 0 {
            return -10_000_000 + (board.rows as i64) * 5;
        }
        let mut active_bits = [0u16; SPARSE_DIM];
        let mut dense = [0.0f32; DENSE_DIM];
        let compute_pe = !self.fast_ready || self.needs_pe;
        let n_act = extract_spatial_features_ex(
            board,
            rem_garbage,
            in_hand,
            avail_mask,
            compute_pe,
            &mut active_bits,
            &mut dense,
        );
        let pred = if self.fast_ready && !self.has_mlp {
            self.predict_linear_extracted(&active_bits[..n_act], &dense)
        } else {
            self.predict_extracted(&active_bits[..n_act], &dense)
        };
        (pred * 100.0).round() as i64
    }

    /// Evaluate the average of two `SpatialValueModel`s with a SINGLE shared feature extraction.
    #[inline]
    pub fn evaluate_board_with_bag_ensemble2(
        &self,
        other: &SpatialValueModel,
        board: &FastBoard,
        rem_garbage: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        use_mlp: bool,
    ) -> i64 {
        let col_h = board.col_heights();
        let max_h = *col_h.iter().max().unwrap() as i64;
        let center_max_h = col_h[3..=6].iter().copied().max().unwrap() as i64;
        if max_h >= 20 || center_max_h >= 19 {
            return 5_000_000 + max_h * 10_000 + center_max_h * 10_000;
        }
        if rem_garbage == 0 {
            return -10_000_000 + (board.rows as i64) * 5;
        }
        let mut active_bits = [0u16; SPARSE_DIM];
        let mut dense = [0.0f32; DENSE_DIM];
        let compute_pe = (!self.fast_ready || self.needs_pe) || (!other.fast_ready || other.needs_pe);
        let n_act = extract_spatial_features_ex(
            board,
            rem_garbage,
            in_hand,
            avail_mask,
            compute_pe,
            &mut active_bits,
            &mut dense,
        );
        let act = &active_bits[..n_act];
        let p1 = if !use_mlp || (self.fast_ready && !self.has_mlp) {
            self.predict_linear_extracted(act, &dense)
        } else {
            self.predict_extracted(act, &dense)
        };
        let p2 = if !use_mlp || (other.fast_ready && !other.has_mlp) {
            other.predict_linear_extracted(act, &dense)
        } else {
            other.predict_extracted(act, &dense)
        };
        (0.5 * (p1 + p2) * 100.0).round() as i64
    }

    #[inline]
    pub fn evaluate_linear_board_with_bag(
        &self,
        board: &FastBoard,
        rem_garbage: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
    ) -> i64 {
        let col_h = board.col_heights();
        let max_h = *col_h.iter().max().unwrap() as i64;
        let center_max_h = col_h[3..=6].iter().copied().max().unwrap() as i64;
        if max_h >= 20 || center_max_h >= 19 {
            return 5_000_000 + max_h * 10_000 + center_max_h * 10_000;
        }
        if rem_garbage == 0 {
            return -10_000_000 + (board.rows as i64) * 5;
        }
        let mut active_bits = [0u16; SPARSE_DIM];
        let mut dense = [0.0f32; DENSE_DIM];
        let compute_pe = !self.fast_ready || self.lin_dense[2] != 0.0;
        let n_act = extract_spatial_features_ex(
            board,
            rem_garbage,
            in_hand,
            avail_mask,
            compute_pe,
            &mut active_bits,
            &mut dense,
        );
        (self.predict_linear_extracted(&active_bits[..n_act], &dense) * 100.0).round() as i64
    }

    #[inline]
    pub fn evaluate_linear_board_with_bag_no_pe_slow(
        &self,
        board: &FastBoard,
        rem_garbage: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
    ) -> i64 {
        let col_h = board.col_heights();
        let max_h = *col_h.iter().max().unwrap() as i64;
        let center_max_h = col_h[3..=6].iter().copied().max().unwrap() as i64;
        if max_h >= 20 || center_max_h >= 19 {
            return 5_000_000 + max_h * 10_000 + center_max_h * 10_000;
        }
        if rem_garbage == 0 {
            return -10_000_000 + (board.rows as i64) * 5;
        }
        let mut active_bits = [0u16; SPARSE_DIM];
        let mut dense = [0.0f32; DENSE_DIM];
        let n_act = extract_spatial_features_ex(
            board,
            rem_garbage,
            in_hand,
            avail_mask,
            false,
            &mut active_bits,
            &mut dense,
        );
        (self.predict_linear_extracted(&active_bits[..n_act], &dense) * 100.0).round() as i64
    }

    #[inline]
    pub fn evaluate_linear_board_with_bag_no_pe(
        &self,
        board: &FastBoard,
        rem_garbage: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
    ) -> i64 {
        if !self.fast_ready {
            return self.evaluate_linear_board_with_bag_no_pe_slow(board, rem_garbage, in_hand, avail_mask);
        }
        let col_h = board.col_heights();
        let mut max_h_u8 = 0u8;
        for &h in &col_h {
            if h > max_h_u8 {
                max_h_u8 = h;
            }
        }
        let max_h = max_h_u8 as i64;
        let center_max_h = col_h[3].max(col_h[4]).max(col_h[5]).max(col_h[6]) as i64;
        if max_h >= 20 || center_max_h >= 19 {
            return 5_000_000 + max_h * 10_000 + center_max_h * 10_000;
        }
        if rem_garbage == 0 {
            return -10_000_000 + (board.rows as i64) * 5;
        }

        let ls = &self.lin_sparse;
        let wd = &self.fast_lin_dense;
        let mut lin = self.fast_lin_bias;

        let g = board.garbage_rows as usize;
        let n = board.rows as usize;

        // 1. Absolute 8x10 spatial window above garbage (`0..80`) via L1 LUT
        let w_end = n.min(g + 8);
        for r in g..w_end {
            let bits = (board.data[r] & 0x3FF) as usize;
            lin += self.fast_row_lut[r - g][bits];
        }

        let mut stack_h = [0i32; 10];
        let mut stack_h_sq: i32 = 0;
        let mut stack_over2_sq: i32 = 0;
        let mut max_stack_h: i32 = 0;
        let mut min_stack_h: i32 = 99;
        for c in 0..10usize {
            let sh = (col_h[c] as i32 - g as i32).max(0);
            stack_h[c] = sh;
            lin += wd[8 + c] * (sh as f32);
            stack_h_sq += sh * sh;
            if sh > 2 {
                let ex = sh - 2;
                stack_over2_sq += ex * ex;
            }
            if sh > max_stack_h {
                max_stack_h = sh;
            }
            if sh < min_stack_h {
                min_stack_h = sh;
            }
            if sh > 8 {
                lin += ls[80 + c];
            }
        }

        let mut stack_cells: i32 = 0;
        let stack_cells_row_g: i32 = if n > g {
            (board.data[g] & 0x3FF).count_ones() as i32
        } else {
            0
        };
        let mut stack_cells_above1: i32 = 0;
        let mut stack_cells_above2: i32 = 0;
        let mut upper_cells: i32 = 0;
        let mut covered_holes: i32 = 0;
        let mut hole_rows: i32 = 0;
        let mut blocks_over_holes: i32 = 0;
        let mut shallow_holes: i32 = 0;
        let mut bottom_covered_holes: i32 = 0;
        let mut row_transitions: i32 = 0;
        let mut col_transitions: i32 = 0;
        let mut near_full_9: i32 = 0;
        let mut near_full_8: i32 = 0;
        let mut even_parity: i32 = 0;
        let mut odd_parity: i32 = 0;

        let mut row_empty_cnt = [0i32; 32];
        let mut row_holes_buf = [0u16; 32];
        let mut above_mask: u16 = 0;
        let mut prev_bits: u16 = 0;

        let mut i = n;
        while i > g {
            i -= 1;
            let bits = board.data[i] & 0x3FF;
            let cnt = bits.count_ones() as i32;
            let rel = i - g;
            stack_cells += cnt;
            if rel >= 1 {
                stack_cells_above1 += cnt;
            }
            if rel >= 2 {
                stack_cells_above2 += cnt;
            }
            upper_cells += (rel as i32) * cnt;
            row_empty_cnt[rel] = 10 - cnt;

            let rholes = (!bits & 0x3FF) & above_mask;
            row_holes_buf[rel] = rholes;
            above_mask |= bits;

            if rholes != 0 {
                let hc = rholes.count_ones() as i32;
                hole_rows += 1;
                covered_holes += hc;
                if n - 1 - i <= 1 {
                    shallow_holes += hc;
                }
                if rel == 0 {
                    bottom_covered_holes += hc;
                }
            }

            let padded = (bits << 1) | 1 | (1 << 11);
            row_transitions += ((padded ^ (padded >> 1)) & 0x7FF).count_ones() as i32;
            col_transitions += (bits ^ prev_bits).count_ones() as i32;
            prev_bits = bits;

            let e_cols = (bits & 0x155).count_ones() as i32;
            let o_cols = cnt - e_cols;
            if (rel & 1) == 0 {
                even_parity += e_cols;
                odd_parity += o_cols;
            } else {
                even_parity += o_cols;
                odd_parity += e_cols;
            }

            if cnt == 9 {
                near_full_9 += 1;
            } else if cnt == 8 {
                near_full_8 += 1;
            }
        }
        if n > g {
            let g_bits = if g > 0 { board.data[g - 1] & 0x3FF } else { 0x3FF };
            col_transitions += (prev_bits ^ g_bits).count_ones() as i32;
        }

        if hole_rows > 0 {
            let mut below_hole: u16 = 0;
            for r in g..n {
                let bits = board.data[r] & 0x3FF;
                blocks_over_holes += (bits & below_hole).count_ones() as i32;
                below_hole |= row_holes_buf[r - g];
            }
        }

        let mut h1_col: Option<usize> = None;
        let mut h2_col: Option<usize> = None;
        let mut h1_blocks: i32 = 0;
        let mut h1_contig_cover: i32 = 0;
        let mut h1_empty_blocking: i32 = 0;
        let mut h1_height: i32 = 0;
        let mut h2_blocks: i32 = 0;
        let mut h2_contig_cover: i32 = 0;
        let mut h2_empty_blocking: i32 = 0;
        let mut h2_extra_empty: i32 = 0;
        let mut h3_blocks: i32 = 0;
        let mut h3_extra_empty: i32 = 0;
        let mut h4_blocks: i32 = 0;
        let mut req1: usize = 0;
        let mut req2: usize = 0;

        if g >= 1 {
            let c1 = (!board.data[g - 1] & 0x3FF).trailing_zeros() as usize;
            if c1 < 10 {
                h1_col = Some(c1);
                lin += ls[90 + c1];
                let ch = col_h[c1] as usize;
                if ch > g {
                    req1 = ch - g;
                    h1_height = req1 as i32;
                    let mut contig = true;
                    for r in g..ch {
                        if (board.data[r] >> c1) & 1 != 0 {
                            h1_blocks += 1;
                            if contig {
                                h1_contig_cover += 1;
                            }
                        } else {
                            contig = false;
                        }
                        h1_empty_blocking += row_empty_cnt[r - g];
                    }
                }
            }
        }
        if g >= 2 {
            let c2 = (!board.data[g - 2] & 0x3FF).trailing_zeros() as usize;
            if c2 < 10 {
                h2_col = Some(c2);
                lin += ls[100 + c2];
                let ch = col_h[c2] as usize;
                if ch > g {
                    req2 = ch - g;
                    let mut contig = true;
                    for r in g..ch {
                        if (board.data[r] >> c2) & 1 != 0 {
                            h2_blocks += 1;
                            if contig {
                                h2_contig_cover += 1;
                            }
                        } else {
                            contig = false;
                        }
                        h2_empty_blocking += row_empty_cnt[r - g];
                    }
                    if req2 > req1 {
                        for rel in req1..req2 {
                            h2_extra_empty += row_empty_cnt[rel];
                        }
                    }
                }
            }
        }
        if g >= 3 {
            let c3 = (!board.data[g - 3] & 0x3FF).trailing_zeros() as usize;
            if c3 < 10 {
                lin += ls[110 + c3];
                let ch = col_h[c3] as usize;
                if ch > g {
                    let req3 = ch - g;
                    for r in g..ch {
                        if (board.data[r] >> c3) & 1 != 0 {
                            h3_blocks += 1;
                        }
                    }
                    let req12 = req1.max(req2);
                    if req3 > req12 {
                        for rel in req12..req3 {
                            h3_extra_empty += row_empty_cnt[rel];
                        }
                    }
                }
            }
        }
        if g >= 4 {
            let c4 = (!board.data[g - 4] & 0x3FF).trailing_zeros() as usize;
            if c4 < 10 {
                let ch = col_h[c4] as usize;
                for r in g..ch {
                    if (board.data[r] >> c4) & 1 != 0 {
                        h4_blocks += 1;
                    }
                }
            }
        }

        // 4. 5x5 window around h1 (`120..145`) + 16. 3x3 pattern (`374..886`) via bit-shifts & LUT
        if let Some(c1) = h1_col {
            let mut pat1: usize = 0;
            for rel in 0..5usize {
                let row_bits = if g + rel < n { board.data[g + rel] & 0x3FF } else { 0 };
                let pad5 = (row_bits << 2) | 0x3u16 | (0x3u16 << 12);
                lin += self.fast_h1_win5_lut[rel][((pad5 >> c1) & 0x1F) as usize];
                if rel < 3 {
                    let pad3 = (row_bits << 1) | 1 | (1 << 11);
                    pat1 |= (((pad3 >> c1) & 7) as usize) << (rel * 3);
                }
            }
            lin += ls[374 + pat1];
        }

        // 5. 5x3 window around h2 (`145..160`) + 17. 3x3 pattern (`886..1398`) via bit-shifts & LUT
        if let Some(c2) = h2_col {
            let mut pat2: usize = 0;
            for rel in 0..5usize {
                let row_bits = if g + rel < n { board.data[g + rel] & 0x3FF } else { 0 };
                let pad3 = (row_bits << 1) | 1 | (1 << 11);
                let m3 = ((pad3 >> c2) & 7) as usize;
                lin += self.fast_h2_win3_lut[rel][m3];
                if rel < 3 {
                    pat2 |= m3 << (rel * 3);
                }
            }
            lin += ls[886 + pat2];
        }

        // 6. Relative h1->h2 & edge bits (`160..166`)
        if let Some(c1) = h1_col {
            if c1 == 0 || c1 == 9 {
                lin += ls[160];
            }
            if let Some(c2) = h2_col {
                if c2 == 0 || c2 == 9 {
                    lin += ls[161];
                }
                let d = (c1 as i32 - c2 as i32).abs();
                if d == 1 {
                    lin += ls[162];
                } else if d == 2 {
                    lin += ls[163];
                } else {
                    lin += ls[164];
                }
                if c2 < c1 {
                    lin += ls[165];
                }
            }
        }

        // 7. Piece in hand (`166..173`) & available bag (`173..180`) via LUT
        if let Some(p) = in_hand {
            if (p as usize) < 7 {
                lin += ls[166 + p as usize];
            }
        }
        lin += self.fast_avail_lut[(avail_mask & 0x7F) as usize];

        let h1_open = g >= 1 && h1_height == 0;
        let h2_open = g >= 2 && h2_blocks == 0;

        // 8. Regime bits (`180..186`)
        if g == 0 && rem_garbage > 0 {
            lin += ls[180];
        }
        if g >= 5 {
            lin += ls[181];
        }
        if rem_garbage <= 9 && (rem_garbage as usize) == g {
            lin += ls[182];
        }
        if h1_open {
            lin += ls[183];
        }
        if h2_open {
            lin += ls[184];
        }
        if h1_open && h2_open {
            lin += ls[185];
        }

        let mut cells_to_uncover_h1: i32 = 0;
        let mut cells_to_uncover_h12: i32 = 0;
        let m1 = h1_col.map_or(0u16, |c| 1u16 << c);
        let m12 = m1 | h2_col.map_or(0u16, |c| 1u16 << c);
        if m12 != 0 && n > g {
            for r in g..n {
                let bits = board.data[r] & 0x3FF;
                let emp = row_empty_cnt[r - g];
                if (bits & m1) != 0 {
                    cells_to_uncover_h1 += emp;
                }
                if (bits & m12) != 0 {
                    cells_to_uncover_h12 += emp;
                }
            }
        }

        let mut bumpiness: i32 = 0;
        let mut sharp_diff: i32 = 0;
        let mut flat_pairs_cnt: i32 = 0;
        let mut dh_b = [0usize; 9];
        for c in 0..9usize {
            let diff = stack_h[c + 1] - stack_h[c];
            if diff == 0 {
                flat_pairs_cnt += 1;
            }
            let d = diff.abs();
            bumpiness += d;
            if d >= 2 {
                let ex = d - 1;
                sharp_diff += ex * ex;
            }
            let bucket = (diff.clamp(-3, 3) + 3) as usize;
            dh_b[c] = bucket;
            lin += ls[186 + c * 7 + bucket];
        }
        // 18. Translation-invariant 3-col surface contour (`1398..1447`)
        let mut seen_3col: u64 = 0;
        for c in 0..8usize {
            let p = dh_b[c] * 7 + dh_b[c + 1];
            let bit = 1u64 << p;
            if (seen_3col & bit) == 0 {
                seen_3col |= bit;
                lin += ls[1398 + p];
            }
        }

        let mut i_dep_depth: i32 = 0;
        let mut i_dep_cols: i32 = 0;
        let mut two_well_cnt: i32 = 0;
        let mut h1_narrow_1: i32 = 0;
        let mut h1_narrow_2plus: i32 = 0;
        let mut well_sum_non_h1: i32 = 0;
        let mut pillars_2plus: i32 = 0;
        let mut top_empty_cols: i32 = 0;

        for c in 0..10usize {
            let left = if c == 0 { 99 } else { stack_h[c - 1] };
            let right = if c == 9 { 99 } else { stack_h[c + 1] };
            let wall_min = left.min(right);
            let well = wall_min - stack_h[c];
            if Some(c) == h1_col && stack_h[c] == 0 {
                if wall_min == 1 {
                    h1_narrow_1 = 1;
                } else if wall_min >= 2 {
                    h1_narrow_2plus = wall_min - 1;
                }
            } else if well >= 3 {
                i_dep_depth += well - 2;
                i_dep_cols += 1;
            } else if well == 2 {
                two_well_cnt += 1;
            }
            if Some(c) != h1_col {
                if well >= 2 {
                    well_sum_non_h1 += well - 1;
                }
                if stack_h[c] == 0 {
                    top_empty_cols += 1;
                }
            }
            let dl = if c == 0 { 99 } else { stack_h[c] - stack_h[c - 1] };
            let dr = if c == 9 { 99 } else { stack_h[c] - stack_h[c + 1] };
            if dl >= 2 && dr >= 2 {
                pillars_2plus += 1;
            }
        }

        let mut h1_fit_cnt = 0.0f32;
        let mut hand_fits_h1 = 0.0f32;
        let mut bag_fit_frac = 0.0f32;
        let mut h1_clean_fit_cnt = 0.0f32;
        let mut hand_clean_fits_h1 = 0.0f32;
        let mut bag_clean_fit_frac = 0.0f32;
        let mut h1_above_h2_cover_risk = 0.0f32;
        let denom_avail = avail_mask.count_ones().max(1) as f32;
        if h1_open {
            if let Some(c1) = h1_col {
                let l1 = if c1 == 0 { 99 } else { stack_h[c1 - 1] };
                let r1 = if c1 == 9 { 99 } else { stack_h[c1 + 1] };
                let l2 = if c1 <= 1 { 99 } else { stack_h[c1 - 2] };
                let r2 = if c1 >= 8 { 99 } else { stack_h[c1 + 2] };
                let mut fits: u8 = 1;
                if l1 == 0 || r1 == 0 { fits |= 1 << 2; }
                if l1 == 0 { fits |= 1 << 3; }
                if r1 == 0 { fits |= 1 << 4; }
                if r1 <= 1 || (l1 == 0 && l2 == 0) { fits |= 1 << 5; }
                if l1 <= 1 || (r1 == 0 && r2 == 0) { fits |= 1 << 6; }
                h1_fit_cnt = fits.count_ones() as f32;
                if let Some(p) = in_hand {
                    if (p as usize) < 7 && ((fits >> p) & 1) != 0 {
                        hand_fits_h1 = 1.0;
                    }
                }
                bag_fit_frac = (fits & avail_mask).count_ones() as f32 / denom_avail;

                let c2_avoid: Option<usize> = if h2_open { h2_col } else { None };
                let avoid = |col: usize| -> bool { c2_avoid == Some(col) };
                let mut clean_fits: u8 = 1;
                if (l1 == 0 && c1 > 0 && !avoid(c1 - 1)) || (r1 == 0 && c1 < 9 && !avoid(c1 + 1)) {
                    clean_fits |= 1 << 2;
                }
                if (l1 == 0 && c1 > 0 && !avoid(c1 - 1))
                    || (r1 == 0 && c1 + 2 < 10 && !avoid(c1 + 1) && !avoid(c1 + 2))
                {
                    clean_fits |= 1 << 3;
                }
                if (r1 == 0 && c1 < 9 && !avoid(c1 + 1))
                    || (l1 == 0 && c1 >= 2 && !avoid(c1 - 1) && !avoid(c1 - 2))
                {
                    clean_fits |= 1 << 4;
                }
                if (r1 <= 1 && c1 < 9 && !avoid(c1 + 1))
                    || (l1 == 0 && l2 == 0 && c1 >= 2 && !avoid(c1 - 1) && !avoid(c1 - 2))
                {
                    clean_fits |= 1 << 5;
                }
                if (l1 <= 1 && c1 > 0 && !avoid(c1 - 1))
                    || (r1 == 0 && r2 == 0 && c1 + 2 < 10 && !avoid(c1 + 1) && !avoid(c1 + 2))
                {
                    clean_fits |= 1 << 6;
                }
                h1_clean_fit_cnt = clean_fits.count_ones() as f32;
                if let Some(p) = in_hand {
                    if (p as usize) < 7 && ((clean_fits >> p) & 1) != 0 {
                        hand_clean_fits_h1 = 1.0;
                    }
                }
                bag_clean_fit_frac = (clean_fits & avail_mask).count_ones() as f32 / denom_avail;
                if let Some(c2) = c2_avoid {
                    if (c1 as i32 - c2 as i32).abs() <= 2 && stack_h[c2] == 0 {
                        h1_above_h2_cover_risk = 1.0;
                    }
                    if h1_clean_fit_cnt <= 1.5 {
                        lin += ls[330];
                    } else if h1_clean_fit_cnt <= 2.5 {
                        lin += ls[331];
                    } else {
                        lin += ls[332];
                    }
                    if hand_clean_fits_h1 > 0.5 {
                        lin += ls[333];
                    } else if hand_fits_h1 > 0.5 {
                        lin += ls[334];
                    }
                }
                // 10. Exact h1 3-col contour (`249..265`) + outer 5-col (`338..348`) + 19. 5-col (`1447..1591`)
                let dl1 = if c1 == 0 { 3 } else { stack_h[c1 - 1].clamp(0, 3) } as usize;
                let dr1 = if c1 == 9 { 3 } else { stack_h[c1 + 1].clamp(0, 3) } as usize;
                lin += ls[249 + dl1 * 4 + dr1];
                let d_l2_5 = if c1 >= 2 { (stack_h[c1 - 2] - stack_h[c1 - 1]).clamp(-2, 2) + 2 } else { 4 } as usize;
                let d_r2_5 = if c1 + 2 < 10 { (stack_h[c1 + 2] - stack_h[c1 + 1]).clamp(-2, 2) + 2 } else { 4 } as usize;
                lin += ls[338 + d_l2_5] + ls[343 + d_r2_5];
                let dl2_3 = if c1 >= 2 { ((stack_h[c1 - 2] - stack_h[c1 - 1]).clamp(-1, 1) + 1) as usize } else { 2 };
                let dr2_3 = if c1 + 2 < 10 { ((stack_h[c1 + 2] - stack_h[c1 + 1]).clamp(-1, 1) + 1) as usize } else { 2 };
                lin += ls[1447 + (dl2_3 * 3 + dr2_3) * 16 + dl1 * 4 + dr1];
            }
        }

        let mut h2_narrow_1 = 0.0f32;
        let mut h2_narrow_2plus = 0.0f32;
        let mut h2_fit_cnt = 0.0f32;
        if h2_open {
            if let Some(c2) = h2_col {
                let l1 = if c2 == 0 { 99 } else { stack_h[c2 - 1] };
                let r1 = if c2 == 9 { 99 } else { stack_h[c2 + 1] };
                let l2 = if c2 <= 1 { 99 } else { stack_h[c2 - 2] };
                let r2 = if c2 >= 8 { 99 } else { stack_h[c2 + 2] };
                let wm = l1.min(r1);
                if wm == 1 {
                    h2_narrow_1 = 1.0;
                } else if wm >= 2 {
                    h2_narrow_2plus = (wm - 1) as f32;
                }
                let mut fits2: u8 = 1;
                if l1 == 0 || r1 == 0 { fits2 |= 1 << 2; }
                if l1 == 0 { fits2 |= 1 << 3; }
                if r1 == 0 { fits2 |= 1 << 4; }
                if r1 <= 1 || (l1 == 0 && l2 == 0) { fits2 |= 1 << 5; }
                if l1 <= 1 || (r1 == 0 && r2 == 0) { fits2 |= 1 << 6; }
                h2_fit_cnt = fits2.count_ones() as f32;
                // 11. Exact h2 3-col contour (`265..281`) + outer 5-col (`348..358`)
                let dl = if c2 == 0 { 3 } else { stack_h[c2 - 1].clamp(0, 3) } as usize;
                let dr = if c2 == 9 { 3 } else { stack_h[c2 + 1].clamp(0, 3) } as usize;
                lin += ls[265 + dl * 4 + dr];
                let d_l2 = if c2 >= 2 { (stack_h[c2 - 2] - stack_h[c2 - 1]).clamp(-2, 2) + 2 } else { 4 } as usize;
                let d_r2 = if c2 + 2 < 10 { (stack_h[c2 + 2] - stack_h[c2 + 1]).clamp(-2, 2) + 2 } else { 4 } as usize;
                lin += ls[348 + d_l2] + ls[353 + d_r2];
            }
        }

        let has_o_avail = in_hand == Some(1) || (avail_mask & 2) != 0;
        let mut clean_o_spots = 0i32;
        let mut total_o_spots = 0i32;
        for c in 0..9usize {
            if stack_h[c] == stack_h[c + 1] {
                if Some(c) != h1_col && Some(c + 1) != h1_col {
                    total_o_spots += 1;
                }
                if stack_h[c] <= 4
                    && Some(c) != h1_col
                    && Some(c + 1) != h1_col
                    && (g < 2 || h2_blocks > 0 || (Some(c) != h2_col && Some(c + 1) != h2_col))
                {
                    clean_o_spots += 1;
                }
            }
        }

        let (row_g_9_aligned, row_g_8_aligned, row_g_clearable_with_h1) = if g >= 1 && n > g {
            if let Some(c1) = h1_col {
                let rg = board.data[g] & 0x3FF;
                let cnt = rg.count_ones();
                let empty_at_c1 = ((rg >> c1) & 1) == 0;
                (
                    if empty_at_c1 && cnt == 9 { 1.0 } else { 0.0 },
                    if empty_at_c1 && cnt == 8 { 1.0 } else { 0.0 },
                    if h1_open && empty_at_c1 && cnt >= 7 { 1.0 } else { 0.0 },
                )
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };

        let mut adj_mask: u16 = 0;
        if let Some(c1) = h1_col {
            adj_mask |= 1u16 << c1;
            if c1 > 0 { adj_mask |= 1u16 << (c1 - 1); }
            if c1 + 1 < 10 { adj_mask |= 1u16 << (c1 + 1); }
        }
        if let Some(c2) = h2_col {
            adj_mask |= 1u16 << c2;
        }
        let mut h12_adj_overhangs: i32 = 0;
        let mut clean_skim_rows: i32 = 0;
        if n > g {
            let mut below_h: u16 = 0;
            for r in g..n {
                let rel = r - g;
                let rh = row_holes_buf[rel];
                if rh != 0 && adj_mask != 0 {
                    h12_adj_overhangs += (rh & adj_mask).count_ones() as i32;
                }
                if row_empty_cnt[rel] <= 2 && below_h == 0 {
                    clean_skim_rows += 1;
                }
                below_h |= rh;
            }
        }

        let max_cliff_around_h1: i32 = if let Some(c1) = h1_col {
            let ch = stack_h[c1];
            let dl = if c1 > 0 { (stack_h[c1 - 1] - ch).max(0) } else { 0 };
            let dr = if c1 + 1 < 10 { (stack_h[c1 + 1] - ch).max(0) } else { 0 };
            dl.max(dr)
        } else {
            0
        };

        // 12. Nonlinear cover & hole threshold buckets (`281..297`)
        if g >= 1 { lin += ls[281 + (h1_blocks.clamp(0, 3)) as usize]; }
        if g >= 2 { lin += ls[285 + (h2_blocks.clamp(0, 3)) as usize]; }
        if g >= 3 { lin += ls[289 + (h3_blocks.clamp(0, 3)) as usize]; }
        lin += ls[293 + (covered_holes.clamp(0, 3)) as usize];

        // 13. h1/h2 interaction, row_g skim, hand tactical bits (`297..313`)
        if h1_open && g >= 2 && h2_blocks == 1 { lin += ls[297]; }
        if h1_open && g >= 2 && h2_blocks >= 2 { lin += ls[298]; }
        if g >= 2 && h1_blocks == 1 && h2_open { lin += ls[299]; }
        let rg_clean = n > g && row_holes_buf[0] == 0;
        let rg_emp = if n > g { row_empty_cnt[0] } else { 10 };
        if g >= 1 && h1_blocks == 1 && rg_clean {
            if rg_emp == 1 {
                lin += ls[300];
            } else if rg_emp == 2 {
                lin += ls[301];
                let emp_mask = !board.data[g] & 0x3FF;
                if (emp_mask & (emp_mask >> 1)) != 0 {
                    lin += ls[303];
                }
            } else if rg_emp == 3 {
                lin += ls[302];
            }
        }
        if h1_open && h2_open {
            if let (Some(c1), Some(c2)) = (h1_col, h2_col) {
                if (c1 as i32 - c2 as i32).abs() == 1 {
                    lin += ls[304];
                } else {
                    lin += ls[305];
                }
            }
        }
        if g >= 1 && h1_blocks >= 1 && h1_contig_cover == 0 { lin += ls[306]; }
        if g >= 1 && h1_blocks >= 1 && n > g && row_holes_buf[0] != 0 { lin += ls[307]; }
        if h1_open && hand_fits_h1 > 0.5 && h2_open { lin += ls[308]; }
        if h1_open && hand_fits_h1 == 0.0 { lin += ls[309]; }
        if in_hand == Some(0) && (h1_narrow_2plus > 0 || h2_narrow_2plus > 0.5 || i_dep_cols > 0) {
            lin += ls[310];
        }
        if in_hand == Some(1) {
            lin += if clean_o_spots == 0 { ls[311] } else { ls[312] };
        }
        // 14. Piece-in-hand x h1_open (`313..327`)
        if let Some(p) = in_hand {
            if (p as usize) < 7 {
                lin += ls[if h1_open { 313 } else { 320 } + p as usize];
            }
        }
        // 15. Stack height regime (`327..330`)
        if max_stack_h <= 2 {
            lin += ls[327];
        } else if max_stack_h >= 6 {
            lin += ls[328];
            if max_stack_h >= 9 {
                lin += ls[329];
            }
        }

        let has_i_avail = in_hand == Some(0) || (avail_mask & 1) != 0;
        if h1_narrow_1 > 0 && hand_fits_h1 == 0.0 { lin += ls[335]; }
        if h1_narrow_2plus > 0 && !has_i_avail { lin += ls[336]; }
        if h2_narrow_2plus > 0.5 && !has_i_avail { lin += ls[337]; }

        // Skim, I-dep, stack-mass, garbage-height (`358..374`)
        lin += ls[358 + (near_full_9.clamp(0, 2) as usize)];
        if clean_skim_rows >= 1 { lin += ls[361]; }
        lin += ls[362 + (i_dep_cols.clamp(0, 2) as usize)];
        if pillars_2plus >= 1 { lin += ls[365]; }
        let sc_bucket = if stack_cells <= 8 { 0 } else if stack_cells <= 16 { 1 } else if stack_cells <= 24 { 2 } else { 3 };
        lin += ls[366 + sc_bucket];
        if g == 4 {
            lin += ls[370];
        } else if g == 5 || g == 6 {
            lin += ls[371];
        } else if g == 7 || g == 8 {
            lin += ls[372];
        } else if g >= 9 {
            lin += ls[373];
        }

        // Direct dense dot product (zero array allocation!)
        let ex13 = (max_h as i32 - 13).max(0);
        let h2_blocked_row_g = if n > g {
            h2_col.map_or(0.0, |c2| if ((board.data[g] >> c2) & 1) != 0 { 1.0 } else { 0.0 })
        } else {
            0.0
        };
        let row_g_empty_when_h1_cov = if g >= 1 && h1_blocks > 0 && n > g { row_empty_cnt[0] as f32 } else { 0.0 };
        let row_g1_empty_when_h1_cov2 = if g >= 1 && h1_blocks >= 2 && n > g + 1 { row_empty_cnt[1] as f32 } else { 0.0 };
        let (h1_left_h, h1_right_h) = if let Some(c1) = h1_col {
            (
                if c1 > 0 { stack_h[c1 - 1] as f32 } else { 0.0 },
                if c1 < 9 { stack_h[c1 + 1] as f32 } else { 0.0 },
            )
        } else {
            (0.0, 0.0)
        };
        let (h2_left_h, h2_right_h) = if let Some(c2) = h2_col {
            (
                if c2 > 0 { stack_h[c2 - 1] as f32 } else { 0.0 },
                if c2 < 9 { stack_h[c2 + 1] as f32 } else { 0.0 },
            )
        } else {
            (0.0, 0.0)
        };
        let row_g_2emp_adj = if rg_clean && rg_emp == 2 {
            let emp_mask = !board.data[g] & 0x3FF;
            if (emp_mask & (emp_mask >> 1)) != 0 { 1.0 } else { 0.0 }
        } else {
            0.0
        };

        lin += wd[0] * (rem_garbage as f32)
            + wd[1] * (g as f32)
            + wd[3] * (stack_cells as f32)
            + wd[4] * (stack_cells_row_g as f32)
            + wd[5] * (stack_cells_above1 as f32)
            + wd[6] * (stack_cells_above2 as f32)
            + wd[7] * (upper_cells as f32)
            + wd[18] * (max_stack_h as f32)
            + wd[19] * (min_stack_h as f32)
            + wd[20] * (stack_h_sq as f32)
            + wd[21] * (stack_over2_sq as f32)
            + wd[22] * ((ex13 * ex13) as f32)
            + wd[23] * (covered_holes as f32)
            + wd[24] * (hole_rows as f32)
            + wd[25] * (blocks_over_holes as f32)
            + wd[26] * (shallow_holes as f32)
            + wd[27] * (bottom_covered_holes as f32)
            + wd[28] * (h1_blocks as f32)
            + wd[29] * (h1_height as f32)
            + wd[30] * (h1_empty_blocking as f32)
            + wd[31] * (h1_narrow_1 as f32)
            + wd[32] * (h1_narrow_2plus as f32)
            + wd[33] * h1_fit_cnt
            + wd[34] * hand_fits_h1
            + wd[35] * bag_fit_frac
            + wd[36] * (h2_blocks as f32)
            + wd[37] * (h2_empty_blocking as f32)
            + wd[38] * (h2_extra_empty as f32)
            + wd[39] * h2_narrow_1
            + wd[40] * h2_narrow_2plus
            + wd[41] * h2_fit_cnt
            + wd[42] * (h3_blocks as f32)
            + wd[43] * (h3_extra_empty as f32)
            + wd[44] * (h4_blocks as f32)
            + wd[45] * (cells_to_uncover_h1 as f32)
            + wd[46] * (cells_to_uncover_h12 as f32)
            + wd[47] * (bumpiness as f32)
            + wd[48] * (sharp_diff as f32)
            + wd[49] * (row_transitions as f32)
            + wd[50] * (col_transitions as f32)
            + wd[51] * (i_dep_depth as f32)
            + wd[52] * (i_dep_cols as f32)
            + wd[53] * (two_well_cnt as f32)
            + wd[54] * (clean_o_spots.min(3) as f32)
            + wd[55] * (total_o_spots.min(4) as f32)
            + wd[56] * (near_full_9 as f32)
            + wd[57] * (near_full_8 as f32)
            + wd[58] * row_g_9_aligned
            + wd[59] * row_g_8_aligned
            + wd[60] * row_g_clearable_with_h1
            + wd[61] * (clean_skim_rows as f32)
            + wd[62] * ((even_parity - odd_parity).abs() as f32)
            + wd[63] * (pillars_2plus as f32)
            + wd[64] * (h12_adj_overhangs as f32)
            + wd[65] * (max_cliff_around_h1 as f32)
            + wd[66] * (if has_o_avail && clean_o_spots == 0 && total_o_spots <= 1 { 1.0 } else { 0.0 })
            + wd[67] * (avail_mask.count_ones() as f32)
            + wd[68] * (if h1_narrow_2plus > 0 && !has_i_avail { 1.0 } else { 0.0 })
            + wd[69] * (if !has_i_avail { i_dep_cols as f32 } else { 0.0 })
            + wd[70] * (if g >= 2 && h2_blocks == 1 && h2_blocked_row_g > 0.5 { 1.0 } else { 0.0 })
            + wd[71] * (if row_g_9_aligned > 0.5 && h2_open { 1.0 } else { 0.0 })
            + wd[72] * (h1_contig_cover as f32)
            + wd[73] * (h2_contig_cover as f32)
            + wd[74] * row_g_empty_when_h1_cov
            + wd[75] * row_g1_empty_when_h1_cov2
            + wd[76] * h1_left_h
            + wd[77] * h1_right_h
            + wd[78] * h2_left_h
            + wd[79] * h2_right_h
            + wd[80] * (well_sum_non_h1 as f32)
            + wd[81] * (flat_pairs_cnt as f32)
            + wd[82] * h1_clean_fit_cnt
            + wd[83] * hand_clean_fits_h1
            + wd[84] * bag_clean_fit_frac
            + wd[85] * (h1_fit_cnt - h1_clean_fit_cnt).max(0.0)
            + wd[86] * row_g_2emp_adj
            + wd[87] * h1_above_h2_cover_risk
            + wd[88] * ((max_stack_h - min_stack_h).max(0) as f32)
            + wd[89] * (top_empty_cols as f32);

        (lin * 100.0).round() as i64
    }

    pub fn save_to_file(&self, path: &str) -> std::io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        let sh1 = if self.fast_ready && self.active_h1 > 0 {
            self.active_h1
        } else {
            SPATIAL_H1
        };
        let sh2 = if self.fast_ready && self.active_h2 > 0 {
            self.active_h2
        } else {
            SPATIAL_H2
        };
        writeln!(
            w,
            "SPATIAL_VAL_V6 {} {} {} {}",
            SPARSE_DIM, DENSE_DIM, sh1, sh2
        )?;
        for j in 0..DENSE_DIM {
            write!(
                w,
                "{}{:.7}",
                if j == 0 { "" } else { " " },
                self.dense_mean[j]
            )?;
        }
        writeln!(w)?;
        for j in 0..DENSE_DIM {
            write!(
                w,
                "{}{:.7}",
                if j == 0 { "" } else { " " },
                self.dense_inv_std[j]
            )?;
        }
        writeln!(w)?;
        writeln!(w, "{:.7}", self.lin_bias)?;
        for i in 0..SPARSE_DIM {
            write!(
                w,
                "{}{:.7}",
                if i == 0 { "" } else { " " },
                self.lin_sparse[i]
            )?;
        }
        writeln!(w)?;
        for j in 0..DENSE_DIM {
            write!(
                w,
                "{}{:.7}",
                if j == 0 { "" } else { " " },
                self.lin_dense[j]
            )?;
        }
        writeln!(w)?;
        for h in 0..sh1 {
            write!(w, "{}{:.7}", if h == 0 { "" } else { " " }, self.b1[h])?;
        }
        writeln!(w)?;
        for i in 0..SPARSE_DIM {
            for h in 0..sh1 {
                write!(
                    w,
                    "{}{:.7}",
                    if h == 0 { "" } else { " " },
                    self.w_sparse[i][h]
                )?;
            }
            writeln!(w)?;
        }
        for j in 0..DENSE_DIM {
            for h in 0..sh1 {
                write!(
                    w,
                    "{}{:.7}",
                    if h == 0 { "" } else { " " },
                    self.w_dense[j][h]
                )?;
            }
            writeln!(w)?;
        }
        for k in 0..sh2 {
            write!(w, "{}{:.7}", if k == 0 { "" } else { " " }, self.b2[k])?;
        }
        writeln!(w)?;
        for i in 0..sh1 {
            for k in 0..sh2 {
                write!(w, "{}{:.7}", if k == 0 { "" } else { " " }, self.w2[i][k])?;
            }
            writeln!(w)?;
        }
        writeln!(w, "{:.7}", self.b3)?;
        for k in 0..sh2 {
            write!(w, "{}{:.7}", if k == 0 { "" } else { " " }, self.w3[k])?;
        }
        writeln!(w)?;
        w.flush()
    }

    pub fn load_from_file(path: &str) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let mut lines = BufReader::new(f).lines();
        let header = lines.next().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "missing header")
        })??;
        let mut next_floats = || -> std::io::Result<Vec<f32>> {
            let line = lines.next().ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated spatial model")
            })??;
            line.split_whitespace()
                .map(|s| {
                    s.parse::<f32>().map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                    })
                })
                .collect()
        };
        let parts: Vec<&str> = header.split_whitespace().collect();
        if parts.len() != 5
            || (parts[0] != "SPATIAL_VAL_V1"
                && parts[0] != "SPATIAL_VAL_V2"
                && parts[0] != "SPATIAL_VAL_V3"
                && parts[0] != "SPATIAL_VAL_V4"
                && parts[0] != "SPATIAL_VAL_V5"
                && parts[0] != "SPATIAL_VAL_V6")
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad SPATIAL_VAL header",
            ));
        }
        let sd: usize = parts[1].parse().unwrap_or(0);
        let dd: usize = parts[2].parse().unwrap_or(0);
        let h1: usize = parts[3].parse().unwrap_or(0);
        let h2: usize = parts[4].parse().unwrap_or(0);
        let sd_ok = sd > 0 && sd <= SPARSE_DIM;
        let dd_ok = dd > 0 && dd <= DENSE_DIM;
        if !sd_ok || !dd_ok || h1 == 0 || h1 > SPATIAL_H1 || h2 == 0 || h2 > SPATIAL_H2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "dimension mismatch in spatial model",
            ));
        }

        let mut m = Self::default();
        let dm = next_floats()?;
        let dis = next_floats()?;
        m.dense_mean[..dd].copy_from_slice(&dm[..dd]);
        m.dense_inv_std[..dd].copy_from_slice(&dis[..dd]);
        m.lin_bias = next_floats()?[0];
        m.lin_sparse[..sd].copy_from_slice(&next_floats()?[..sd]);
        m.lin_dense[..dd].copy_from_slice(&next_floats()?[..dd]);
        m.b1[..h1].copy_from_slice(&next_floats()?[..h1]);
        for i in 0..sd {
            m.w_sparse[i][..h1].copy_from_slice(&next_floats()?[..h1]);
        }
        for j in 0..dd {
            m.w_dense[j][..h1].copy_from_slice(&next_floats()?[..h1]);
        }
        m.b2[..h2].copy_from_slice(&next_floats()?[..h2]);
        for i in 0..h1 {
            m.w2[i][..h2].copy_from_slice(&next_floats()?[..h2]);
        }
        m.b3 = next_floats()?[0];
        m.w3[..h2].copy_from_slice(&next_floats()?[..h2]);
        m.prepare_fast();
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::fast::EMPTY_ROW;

    #[test]
    fn test_spatial_feature_invariants_and_fast_folding() {
        let mut fb = FastBoard::empty();
        fb.data[0] = EMPTY_ROW | (0x3FF & !(1u16 << 3)); // h2 col = 3
        fb.data[1] = EMPTY_ROW | (0x3FF & !(1u16 << 7)); // h1 col = 7
        fb.data[2] = EMPTY_ROW | ((0x3FF & !(1u16 << 7)) & !(1u16 << 8)); // 8 filled, empty at 7 & 8
        fb.garbage_rows = 2;
        fb.rows = 3;

        let mut active = [0u16; SPARSE_DIM];
        let mut dense = [0.0f32; DENSE_DIM];
        let n_act = extract_spatial_features(&fb, 50, Some(0), 0x7F, &mut active, &mut dense);
        assert!(n_act > 10 && n_act <= SPARSE_DIM);
        for &bit in &active[..n_act] {
            assert!((bit as usize) < SPARSE_DIM);
        }
        // Check no duplicate active indices
        let mut seen = [false; SPARSE_DIM];
        for &bit in &active[..n_act] {
            assert!(!seen[bit as usize], "duplicate bit {}", bit);
            seen[bit as usize] = true;
        }
        assert_eq!(dense[0], 50.0); // rem_g
        assert_eq!(dense[1], 2.0); // g
        assert_eq!(dense[3], 8.0); // stack_cells
        assert_eq!(dense[58], 0.0);
        assert_eq!(dense[59], 1.0); // row_g_8_aligned (empty at 7 and 8; col 3 is filled!)
        assert_eq!(dense[70], 1.0); // h2_only_row_g_blocked (h2=3 has 1 block on row g)
        assert_eq!(dense[71], 0.0); // h1_ds_clears_rg_open_h2
        assert_eq!(dense[72], 0.0); // h1_contig_cover (h1=7 empty on row g)
        assert_eq!(dense[73], 1.0); // h2_contig_cover (h2=3 filled on row g)

        // Check row_g_9_aligned + h2_only_row_g_blocked + h1_ds_clears_rg_open_h2 + contig covers
        fb.data[2] = EMPTY_ROW | (0x3FF & !(1u16 << 7)); // row g has 9 filled, col 3 filled, col 7 empty
        fb.data[3] = EMPTY_ROW | (1u16 << 3) | (1u16 << 7); // row g+1 filled at 3 and 7 (contiguous for h2=2, gap for h1=0)
        fb.rows = 4;
        let _ = extract_spatial_features(&fb, 50, Some(1), 0x7E, &mut active, &mut dense);
        assert_eq!(dense[58], 1.0); // row_g_9_aligned
        assert_eq!(dense[70], 0.0); // h2 has 2 blocks
        assert_eq!(dense[71], 0.0); // h2 is blocked
        assert_eq!(dense[72], 0.0); // h1 empty at row g -> contig=0
        assert_eq!(dense[73], 2.0); // h2 contiguous at row g and g+1 -> contig=2

        fb.data[3] = EMPTY_ROW;
        fb.rows = 3;
        let _ = extract_spatial_features(&fb, 50, Some(1), 0x7E, &mut active, &mut dense);
        assert_eq!(dense[70], 1.0); // h2_only_row_g_blocked (h2=3 has 1 block on row g)

        // Now check h2 open + row_g_9_aligned
        fb.data[0] = EMPTY_ROW | (0x3FF & !(1u16 << 7)); // h2 col = 7 (same as h1)
        let n_act = extract_spatial_features(&fb, 50, Some(1), 0x7E, &mut active, &mut dense);
        assert_eq!(dense[58], 1.0); // row_g_9_aligned
        assert_eq!(dense[70], 0.0); // h2 is open
        assert_eq!(dense[71], 1.0); // h1_ds_clears_rg_open_h2
        assert_eq!(dense[72], 0.0);
        assert_eq!(dense[73], 0.0);

        let mut m = SpatialValueModel::default();
        for j in 0..DENSE_DIM {
            m.dense_mean[j] = (j as f32) * 0.5;
            m.dense_inv_std[j] = 0.25 + (j as f32) * 0.01;
            m.lin_dense[j] = ((j as i32 % 5) - 2) as f32 * 0.1;
            for h in 0..SPATIAL_H1 {
                m.w_dense[j][h] = (((j * 7 + h) % 11) as f32 - 5.0) * 0.02;
            }
        }
        for i in 0..SPARSE_DIM {
            m.lin_sparse[i] = ((i as i32 % 7) - 3) as f32 * 0.05;
            for h in 0..SPATIAL_H1 {
                m.w_sparse[i][h] = (((i * 3 + h) % 9) as f32 - 4.0) * 0.03;
            }
        }
        for h in 0..SPATIAL_H1 {
            m.b1[h] = (h as f32) * 0.01 - 0.3;
            for k in 0..SPATIAL_H2 {
                m.w2[h][k] = (((h * 5 + k) % 7) as f32 - 3.0) * 0.04;
            }
        }
        for k in 0..SPATIAL_H2 {
            m.b2[k] = 0.05;
            m.w3[k] = 0.1 * ((k as i32 % 3) - 1) as f32;
        }
        m.lin_bias = 1.25;
        m.b3 = -0.2;

        let raw_pred = m.predict_extracted(&active[..n_act], &dense);
        let raw_lin = m.predict_linear_extracted(&active[..n_act], &dense);
        m.prepare_fast();
        let fast_pred = m.predict_extracted(&active[..n_act], &dense);
        let fast_lin = m.predict_linear_extracted(&active[..n_act], &dense);
        assert!((raw_pred - fast_pred).abs() < 1e-4, "{} vs {}", raw_pred, fast_pred);
        assert!((raw_lin - fast_lin).abs() < 1e-4, "lin {} vs {}", raw_lin, fast_lin);
        assert_eq!(
            m.evaluate_board_with_bag(&fb, 50, Some(1), 0x7E),
            (fast_pred * 100.0).round() as i64
        );
        assert_eq!(
            m.evaluate_linear_board_with_bag(&fb, 50, Some(1), 0x7E),
            (fast_lin * 100.0).round() as i64
        );

        let tmp = std::env::temp_dir().join("test_spatial_v2_roundtrip.txt");
        let tmp_str = tmp.to_str().unwrap();
        m.save_to_file(tmp_str).unwrap();
        let m2 = SpatialValueModel::load_from_file(tmp_str).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let reload_pred = m2.predict_extracted(&active[..n_act], &dense);
        let reload_lin = m2.predict_linear_extracted(&active[..n_act], &dense);
        assert!((fast_pred - reload_pred).abs() < 1e-3, "{} vs {}", fast_pred, reload_pred);
        assert!((fast_lin - reload_lin).abs() < 1e-3, "lin {} vs {}", fast_lin, reload_lin);

        // Verify OOD dense values: linear stays unclamped, MLP z is clamped to [-3, 3] and matches raw/fast
        let mut ood_dense = dense;
        ood_dense[23] = 50.0; // z >> +3.0
        ood_dense[67] = 0.0;  // z << -3.0 (dense_mean[67] = 33.5, dense_inv_std[67] = 0.92)
        m.fast_ready = false;
        let ood_raw = m.predict_extracted(&active[..n_act], &ood_dense);
        let ood_raw_lin = m.predict_linear_extracted(&active[..n_act], &ood_dense);
        m.prepare_fast();
        let ood_fast = m.predict_extracted(&active[..n_act], &ood_dense);
        let ood_fast_lin = m.predict_linear_extracted(&active[..n_act], &ood_dense);
        assert!((ood_raw - ood_fast).abs() < 1e-3, "ood {} vs {}", ood_raw, ood_fast);
        assert!((ood_raw_lin - ood_fast_lin).abs() < 1e-3, "ood_lin {} vs {}", ood_raw_lin, ood_fast_lin);
        assert!((ood_fast - ood_fast_lin).abs() <= 5.0, "mlp_sat exceeded +-5.0: {}", ood_fast - ood_fast_lin);

        // Verify has_mlp == false and needs_pe == false fast-paths match exact calculation
        let mut m_lin = m.clone();
        m_lin.b3 = 0.0;
        m_lin.w3 = [0.0; SPATIAL_H2];
        m_lin.lin_dense[2] = 0.0;
        m_lin.w_dense[2] = [0.0; SPATIAL_H1];
        m_lin.fast_ready = false;
        let expected = m_lin.evaluate_board_with_bag(&fb, 50, Some(1), 0x7E);
        m_lin.prepare_fast();
        assert!(!m_lin.has_mlp);
        assert!(!m_lin.needs_pe);
        assert_eq!(m_lin.evaluate_board_with_bag(&fb, 50, Some(1), 0x7E), expected);
        assert_eq!(m_lin.evaluate_linear_board_with_bag(&fb, 50, Some(1), 0x7E), expected);
        assert_eq!(m_lin.evaluate_linear_board_with_bag_no_pe(&fb, 50, Some(1), 0x7E), expected);
    }

    #[test]
    fn test_fast_linear_bc4_parity_and_bench() {
        let model_path = "../models/spatial_bc4.txt";
        let mut m = SpatialValueModel::load_from_file(model_path)
            .expect("load models/spatial_bc4.txt");
        m.prepare_fast();

        let mut rng: u64 = 0x123456789ABCDEF0;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        let mut boards = Vec::with_capacity(4096);
        for _ in 0..4096 {
            let mut b = FastBoard::empty();
            let g = (next_u64() % 10) as usize;
            let extra = (next_u64() % 10) as usize;
            for r in 0..g {
                let h = (next_u64() % 10) as usize;
                b.data[r] = 0xFFFFu16 & !(1u16 << h);
            }
            let mut max_r = g;
            for rel in 0..extra {
                let r = g + rel;
                if r >= 20 { break; }
                let mask = (next_u64() as u16) & 0x3FF;
                if mask != 0x3FF {
                    b.data[r] = 0xFC00 | mask;
                    if mask != 0 { max_r = r + 1; }
                }
            }
            b.rows = max_r as u8;
            b.garbage_rows = g as u8;
            let rem_g = (g as u16) + ((next_u64() % 90) as u16);
            let in_hand = {
                let v = (next_u64() % 8) as u8;
                if v < 7 { Some(v) } else { None }
            };
            let avail = (next_u64() as u8) & 0x7F;
            boards.push((b, rem_g, in_hand, avail));
        }

        let mut max_diff = 0i64;
        let mut n_diff = 0usize;
        for &(b, rem_g, ih, av) in &boards {
            let s_slow = m.evaluate_linear_board_with_bag_no_pe_slow(&b, rem_g, ih, av);
            let s_fast = m.evaluate_linear_board_with_bag_no_pe(&b, rem_g, ih, av);
            let d = (s_fast - s_slow).abs();
            if d > max_diff { max_diff = d; }
            if d > 0 { n_diff += 1; }
        }
        eprintln!(
            "BC4Pre parity on 4096 boards: max_diff={} cp, n_diff={}/4096",
            max_diff, n_diff
        );
        assert!(max_diff <= 1, "max_diff={} exceeded 1 centipiece!", max_diff);

        let iters = 200usize;
        let t0 = std::time::Instant::now();
        let mut acc_slow = 0i64;
        for _ in 0..iters {
            for &(b, rem_g, ih, av) in &boards {
                acc_slow = acc_slow.wrapping_add(m.evaluate_linear_board_with_bag_no_pe_slow(&b, rem_g, ih, av));
            }
        }
        let dt_slow = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut acc_fast = 0i64;
        for _ in 0..iters {
            for &(b, rem_g, ih, av) in &boards {
                acc_fast = acc_fast.wrapping_add(m.evaluate_linear_board_with_bag_no_pe(&b, rem_g, ih, av));
            }
        }
        let dt_fast = t1.elapsed().as_secs_f64();
        let n_evals = (iters * boards.len()) as f64;
        eprintln!(
            "BC4Pre bench ({:.0} evals): slow={:.1} ns/eval | fast={:.1} ns/eval | speedup={:.2}x (chk {} {})",
            n_evals,
            dt_slow * 1e9 / n_evals,
            dt_fast * 1e9 / n_evals,
            dt_slow / dt_fast,
            acc_slow & 0xFF,
            acc_fast & 0xFF
        );
    }
}
