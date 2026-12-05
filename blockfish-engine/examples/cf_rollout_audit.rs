use blockfish::{
    ai::{
        fast::{idx_to_color, FastBoard, FastShapeTable},
        BeamConfig, FastAI, GameContext, Snapshot, SpatialValueModel,
    },
    BasicMatrix, Color,
};
use std::convert::TryInto;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
struct SvCand {
    board: FastBoard,
    orig_rows: u8,
    raw44: [u8; 44],
    rem_g: u16,
    held: Option<u8>,
    next5: [u8; 5],
    bag_mask: u8,
    lines: u8,
    ds: u8,
    v_search: f32,
}

#[derive(Clone)]
struct SvDecision {
    seed: u32,
    step: u16,
    _rem_pcs: u16,
    cands: Vec<SvCand>,
}

fn load_bfsv0001(path: &str) -> Vec<SvDecision> {
    let data = std::fs::read(path).expect("read BFSV0001 file");
    assert!(data.len() >= 16 && &data[0..8] == b"BFSV0001", "bad BFSV0001 magic");
    let n_games = u32::from_le_bytes(data[8..12].try_into().unwrap());
    let n_decs = u32::from_le_bytes(data[12..16].try_into().unwrap());
    let mut off = 16usize;
    let mut out = Vec::with_capacity(n_decs as usize);
    for _ in 0..n_decs {
        if off + 12 > data.len() {
            break;
        }
        let seed = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let step = u16::from_le_bytes(data[off + 4..off + 6].try_into().unwrap());
        let rem_pcs = u16::from_le_bytes(data[off + 6..off + 8].try_into().unwrap());
        let n_cands = data[off + 8] as usize;
        off += 12;
        let mut cands = Vec::with_capacity(n_cands);
        for _ in 0..n_cands {
            let rec = &data[off..off + 48];
            off += 48;
            let mut b = FastBoard::empty();
            let rows = rec[32];
            let g_rows = rec[33];
            for r in 0..16 {
                let bits = u16::from_le_bytes([rec[2 * r], rec[2 * r + 1]]) & 0x3FF;
                if r < rows as usize {
                    b.data[r] = bits | 0xFC00;
                }
            }
            b.rows = rows.min(16);
            b.garbage_rows = g_rows.min(b.rows);
            let rem_g = rec[34] as u16;
            let held = if rec[35] < 7 { Some(rec[35]) } else { None };
            let mut next5 = [7u8; 5];
            next5.copy_from_slice(&rec[36..41]);
            let bag_mask = rec[41];
            let lines = rec[42];
            let ds = rec[43];
            let v_search = f32::from_le_bytes(rec[44..48].try_into().unwrap());
            let mut raw44 = [0u8; 44];
            raw44.copy_from_slice(&rec[0..44]);
            cands.push(SvCand {
                board: b,
                orig_rows: rows,
                raw44,
                rem_g,
                held,
                next5,
                bag_mask,
                lines,
                ds,
                v_search,
            });
        }
        out.push(SvDecision {
            seed,
            step,
            _rem_pcs: rem_pcs,
            cands,
        });
    }
    eprintln!(
        "Loaded BFSV0001 {}: {} games, {} decisions",
        path,
        n_games,
        out.len()
    );
    out
}

#[inline]
fn next_u64(rng: &mut u64) -> u64 {
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *rng
}

/// Generate a CRN 7-bag future piece stream starting from `bag_mask` (remaining pieces in current bag).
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
        // Fisher-Yates shuffle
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

/// Generate a CRN non-adjacent garbage hole stream (`hole[i] != prev_hole`).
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

/// Spawn cheese lines using a deterministic CRN hole stream `holes[hole_cursor..]`.
/// Matches `block-stacker` (`min_height=4` if `lines_cleared > 0`, else `max_height=9`).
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

/// Play a 100% legal `p=5` rollout to 100L completion from a candidate afterstate `cand`,
/// using the shared CRN future piece stream `tail_pieces` and CRN garbage hole stream `holes`.
/// Returns `(pieces_after_cand_move, topout)`.
fn rollout_from_cand(
    cand: &SvCand,
    tail_pieces: &[u8],
    holes: &[u8],
    ai: &mut FastAI,
    fst: &FastShapeTable,
) -> (usize, bool) {
    let mut b = cand.board;
    let mut rem_g = cand.rem_g;
    let mut hole_cursor = 0usize;

    // 1. Apply post-move cheese spawn for the candidate move itself (BFSV0001 stores pre-spawn afterstate).
    if rem_g == 0 {
        return (0, false);
    }
    if !spawn_cheese_crn(&mut b, rem_g, cand.lines, holes, &mut hole_cursor) {
        return (350, true);
    }

    // 2. Build full remaining piece queue: valid entries of `cand.next5` followed by `tail_pieces`.
    let mut stream: Vec<u8> = Vec::with_capacity(5 + tail_pieces.len());
    for &p in &cand.next5 {
        if p < 7 {
            stream.push(p);
        }
    }
    let n_vis_prefix = stream.len();
    stream.extend_from_slice(tail_pieces);

    // Maintain exact 7-bag mask starting from `cand.bag_mask` (pieces remaining after `cand.next5`)
    // and consuming each piece of `tail_pieces` strictly as it enters the legal 6-piece window.
    let mut cur_bag_mask: u8 = if cand.bag_mask == 0 {
        0x7F
    } else {
        cand.bag_mask & 0x7F
    };
    let mut revealed_tail = 0usize;

    let mut held: Option<u8> = cand.held;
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
            assert!(
                (cur_bag_mask & bit) != 0,
                "CRN bag_mask desync: piece {} not in mask {:07b}",
                p,
                cur_bag_mask
            );
            cur_bag_mask &= !bit;
            if cur_bag_mask == 0 {
                cur_bag_mask = 0x7F;
            }
            revealed_tail += 1;
        }

        // Strictly legal p=5 snapshot: current piece + 5 next previews (6 pieces total).
        let queue: Vec<Color> = (0..6).map(|k| idx_to_color(stream[q_idx + k] as usize)).collect();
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
        // Update hold & queue cursor identically to Guideline SRS.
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

#[derive(Clone, Debug)]
struct PairResult {
    rem_g: u16,
    dv_search: f64,  // V_8ply(a_k) - V_8ply(a_0) (> 0 means V_8ply prefers a_0)
    dc_true: f64,    // mean_CRN[C(a_k) - C(a_0)] (> 0 means a_0 truly finished faster)
    dc_se: f64,      // standard error of dc_true across M CRN worlds
    c0_mean: f64,
    _ck_mean: f64,
    ds0: u8,
    dsk: u8,
    top0: usize,
    topk: usize,
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    if n < 2.0 {
        return (0.0, 0.0, 0.0);
    }
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let r = if vx > 1e-12 && vy > 1e-12 {
        num / (vx * vy).sqrt()
    } else {
        0.0
    };
    let slope = if vx > 1e-12 { num / vx } else { 0.0 };
    let intercept = my - slope * mx;
    (r, slope, intercept)
}

fn ranks(vals: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![0.0; vals.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && (vals[idx[j + 1]] - vals[idx[i]]).abs() < 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * (i + j) as f64 + 1.0;
        for k in i..=j {
            out[idx[k]] = avg_rank;
        }
        i = j + 1;
    }
    out
}

fn spearman_rho(xs: &[f64], ys: &[f64]) -> f64 {
    let rx = ranks(xs);
    let ry = ranks(ys);
    pearson_r(&rx, &ry).0
}

fn summarize_bucket(label: &str, pairs: &[&PairResult]) {
    if pairs.is_empty() {
        println!("  {:28} n=  0", label);
        return;
    }
    let n = pairs.len() as f64;
    let dv: Vec<f64> = pairs.iter().map(|p| p.dv_search).collect();
    let dc: Vec<f64> = pairs.iter().map(|p| p.dc_true).collect();
    let mean_dv = dv.iter().sum::<f64>() / n;
    let mean_dc = dc.iter().sum::<f64>() / n;
    let mean_se = pairs.iter().map(|p| p.dc_se).sum::<f64>() / n;
    let pos = pairs.iter().filter(|p| p.dc_true > 1e-9).count();
    let neg = pairs.iter().filter(|p| p.dc_true < -1e-9).count();
    let tie = pairs.len() - pos - neg;
    let sig_agree = pairs.iter().filter(|p| p.dc_true > 1.5 * p.dc_se).count();
    let sig_flip = pairs.iter().filter(|p| p.dc_true < -1.5 * p.dc_se).count();
    let agree_pct = if pos + neg > 0 {
        100.0 * pos as f64 / (pos + neg) as f64
    } else {
        0.0
    };
    let (r, slope, _) = pearson_r(&dv, &dc);
    println!(
        "  {:28} n={:3} | dV={:+5.2} dC={:+5.2} (SE={:4.2}) | agree={:5.1}% ({}+/{}-/{}=) | sig(+/-)={}/{} | r={:+.3} slp={:+.2}",
        label,
        pairs.len(),
        mean_dv,
        mean_dc,
        mean_se,
        agree_pct,
        pos,
        neg,
        tie,
        sig_agree,
        sig_flip,
        r,
        slope
    );
}

fn main() {
    let t0 = Instant::now();
    let sv_path = std::env::var("SV_BIN").unwrap_or_else(|_| "data/champ_sv_b02.bin".to_string());
    let n_decs_sample: usize = std::env::var("N_DECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(48);
    let m_worlds: usize = std::env::var("M_WORLDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let beam_w: usize = std::env::var("ROLLOUT_BEAM_W")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let mpr: usize = std::env::var("ROLLOUT_MPR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let min_rem_g: u16 = std::env::var("MIN_REM_G")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let max_rem_g: u16 = std::env::var("MAX_REM_G")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(80);
    let audit_seed: u64 = std::env::var("AUDIT_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20261204);

    let rerank_only = std::env::var("SPATIAL_RERANK_ONLY")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let high_leverage = std::env::var("HIGH_LEVERAGE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let dump_cf_bin = std::env::var("DUMP_CF_BIN").ok();

    let all_decs = load_bfsv0001(&sv_path);
    let excluded_over16 = all_decs
        .iter()
        .filter(|d| d.cands.iter().any(|c| c.orig_rows > 16))
        .count();
    let intact_decs: Vec<&SvDecision> = all_decs
        .iter()
        .filter(|d| {
            d.cands.len() >= 3
                && d.cands.iter().all(|c| c.orig_rows <= 16 && c.v_search.is_finite())
                && d.cands[0].rem_g >= min_rem_g
                && d.cands[0].rem_g <= max_rem_g
        })
        .collect();
    let mut rng_s = audit_seed ^ 0xA5A5_5A5A_1234_5678u64;
    let shuffle = |v: &mut Vec<(usize, usize, u8, &SvDecision)>, r: &mut u64| {
        for i in (1..v.len()).rev() {
            let j = ((next_u64(r) >> 32) as usize) % (i + 1);
            v.swap(i, j);
        }
    };

    struct DecTask {
        dec: SvDecision,
        best_i: usize,
        alt_indices: Vec<usize>,
        bucket_flag: u8,
        worlds_pieces: Vec<Vec<u8>>,
        worlds_holes: Vec<Vec<u8>>,
    }

    let mut dec_tasks: Vec<DecTask> = Vec::with_capacity(n_decs_sample);
    let eligible_total: usize;

    if high_leverage {
        // Partition intact decisions into 3 high-leverage counterfactual buckets (2 cands per dec):
        //   bucket 0 (40%): both ds==0 with dV in [0.10, 2.50]
        //   bucket 1 (35%): 0ds vs ds>0 trade-off (highest-ranked opposite-ds in top 6)
        //   bucket 2 (25%): close runner-up (rank #2, dV in [0.05, 1.50])
        let mut b0: Vec<(usize, usize, u8, &SvDecision)> = Vec::new();
        let mut b1: Vec<(usize, usize, u8, &SvDecision)> = Vec::new();
        let mut b2: Vec<(usize, usize, u8, &SvDecision)> = Vec::new();
        for &d in &intact_decs {
            let mut order: Vec<usize> = (0..d.cands.len()).collect();
            order.sort_by(|&a, &b| {
                d.cands[a]
                    .v_search
                    .partial_cmp(&d.cands[b].v_search)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let best_i = order[0];
            let best = &d.cands[best_i];
            let opp_opt = order
                .iter()
                .skip(1)
                .take(5)
                .copied()
                .find(|&ci| (d.cands[ci].ds > 0) != (best.ds > 0));
            let zds_opt = if best.ds == 0 {
                order.iter().skip(1).take(5).copied().find(|&ci| {
                    let dv = d.cands[ci].v_search - best.v_search;
                    d.cands[ci].ds == 0 && dv >= 0.10 && dv <= 2.50
                })
            } else {
                None
            };
            let r2 = order[1];
            let dv2 = d.cands[r2].v_search - best.v_search;

            if dv2 >= 0.02 && dv2 <= 0.60 {
                b2.push((best_i, r2, 2, d));
            } else if let Some(alt_i) = zds_opt {
                b0.push((best_i, alt_i, 0, d));
            } else if let Some(alt_i) = opp_opt {
                b1.push((best_i, alt_i, 1, d));
            }
        }
        eligible_total = b0.len() + b1.len() + b2.len();
        shuffle(&mut b0, &mut rng_s);
        shuffle(&mut b1, &mut rng_s);
        shuffle(&mut b2, &mut rng_s);
        let n2 = (n_decs_sample * 25 / 100).min(b2.len());
        let n0 = (n_decs_sample * 40 / 100).min(b0.len());
        let n1 = n_decs_sample.saturating_sub(n0 + n2).min(b1.len());
        let mut chosen: Vec<(usize, usize, u8, &SvDecision)> = Vec::with_capacity(n_decs_sample);
        let max_len = n0.max(n1).max(n2);
        for i in 0..max_len {
            if i < n0 { chosen.push(b0[i]); }
            if i < n1 { chosen.push(b1[i]); }
            if i < n2 { chosen.push(b2[i]); }
        }
        eprintln!(
            "High-leverage CRN sampling: bucket0(both_zds)={}/{}, bucket1(ds_tradeoff)={}/{}, bucket2(close_r2)={}/{}",
            n0, b0.len(), n1, b1.len(), n2, b2.len()
        );
        for (best_i, alt_i, bflag, dec) in chosen {
            let best = &dec.cands[best_i];
            let init_prev_hole = if best.board.garbage_rows > 0 {
                let h = (!best.board.data[0] & 0x3FF).trailing_zeros() as u8;
                if h < 10 { Some(h) } else { None }
            } else {
                None
            };
            let mut rng = audit_seed
                .wrapping_add((dec.seed as u64).wrapping_mul(0x9E3779B97F4A7C15))
                .wrapping_add((dec.step as u64).wrapping_mul(0xBF58476D1CE4E5B9));
            let mut worlds_pieces = Vec::with_capacity(m_worlds);
            let mut worlds_holes = Vec::with_capacity(m_worlds);
            for _ in 0..m_worlds {
                worlds_pieces.push(gen_crn_pieces(best.bag_mask, 360, &mut rng));
                worlds_holes.push(gen_crn_holes(init_prev_hole, 110, &mut rng));
            }
            dec_tasks.push(DecTask {
                dec: dec.clone(),
                best_i,
                alt_indices: vec![alt_i],
                bucket_flag: bflag,
                worlds_pieces,
                worlds_holes,
            });
        }
    } else {
        let mut early: Vec<(usize, usize, u8, &SvDecision)> = intact_decs
            .iter()
            .copied()
            .filter(|d| d.cands.len() >= 5 && d.cands[0].rem_g >= min_rem_g.max(60))
            .map(|d| (0, 0, 0, d))
            .collect();
        let mut mid: Vec<(usize, usize, u8, &SvDecision)> = intact_decs
            .iter()
            .copied()
            .filter(|d| d.cands.len() >= 5 && d.cands[0].rem_g >= min_rem_g.max(35) && d.cands[0].rem_g < 60)
            .map(|d| (0, 0, 0, d))
            .collect();
        let mut late: Vec<(usize, usize, u8, &SvDecision)> = intact_decs
            .iter()
            .copied()
            .filter(|d| d.cands.len() >= 5 && d.cands[0].rem_g < 35)
            .map(|d| (0, 0, 0, d))
            .collect();
        eligible_total = early.len() + mid.len() + late.len();
        shuffle(&mut early, &mut rng_s);
        shuffle(&mut mid, &mut rng_s);
        shuffle(&mut late, &mut rng_s);
        let per_phase = (n_decs_sample / 3).max(1);
        let mut chosen: Vec<&SvDecision> = Vec::with_capacity(n_decs_sample);
        for i in 0..per_phase {
            if let Some(d) = early.get(i) { chosen.push(d.3); }
            if let Some(d) = mid.get(i) { chosen.push(d.3); }
            if let Some(d) = late.get(i) { chosen.push(d.3); }
        }
        let mut extra_i = per_phase;
        while chosen.len() < n_decs_sample {
            if let Some(d) = late.get(extra_i) { chosen.push(d.3); } else { break; }
            extra_i += 1;
        }
        for dec in chosen {
            let mut order: Vec<usize> = (0..dec.cands.len()).collect();
            order.sort_by(|&a, &b| {
                dec.cands[a]
                    .v_search
                    .partial_cmp(&dec.cands[b].v_search)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let best_i = order[0];
            let best = &dec.cands[best_i];
            let mut alt_indices: Vec<usize> = Vec::new();
            if order.len() > 1 {
                alt_indices.push(order[1]);
            }
            let far_rank = (order.len() - 1).min(4);
            if far_rank > 1 {
                alt_indices.push(order[far_rank]);
            }
            if let Some(&opp_i) = order
                .iter()
                .skip(1)
                .take(7)
                .find(|&&ci| (dec.cands[ci].ds > 0) != (best.ds > 0))
            {
                if !alt_indices.contains(&opp_i) {
                    alt_indices.push(opp_i);
                }
            }
            let init_prev_hole = if best.board.garbage_rows > 0 {
                let h = (!best.board.data[0] & 0x3FF).trailing_zeros() as u8;
                if h < 10 { Some(h) } else { None }
            } else {
                None
            };
            let mut rng = audit_seed
                .wrapping_add((dec.seed as u64).wrapping_mul(0x9E3779B97F4A7C15))
                .wrapping_add((dec.step as u64).wrapping_mul(0xBF58476D1CE4E5B9));
            let mut worlds_pieces = Vec::with_capacity(m_worlds);
            let mut worlds_holes = Vec::with_capacity(m_worlds);
            for _ in 0..m_worlds {
                worlds_pieces.push(gen_crn_pieces(best.bag_mask, 360, &mut rng));
                worlds_holes.push(gen_crn_holes(init_prev_hole, 110, &mut rng));
            }
            dec_tasks.push(DecTask {
                dec: dec.clone(),
                best_i,
                alt_indices,
                bucket_flag: 0,
                worlds_pieces,
                worlds_holes,
            });
        }
    }

    eprintln!(
        "Filtered intact boards (all cands rows <= 16): excluded {} decisions with rows > 16",
        excluded_over16
    );
    assert!(!dec_tasks.is_empty(), "no eligible decisions");

    let model_path = std::env::var("SPATIAL_MODEL")
        .unwrap_or_else(|_| "models/spatial_bc4.txt".to_string());
    let sm = Arc::new(SpatialValueModel::load_from_file(&model_path).expect("load spatial_bc4"));
    let mut cfg = BeamConfig::default();
    cfg.spatial_model = Some(sm);
    cfg.spatial_rerank_only = rerank_only;
    cfg.beam_width = beam_w;
    cfg.max_per_root = mpr;
    cfg.rollout_horizon = 0;
    cfg.rollout_samples = 1;
    cfg.pimc_worlds = 0;
    cfg.root_pimc_worlds = 0;

    let mut policy_desc = format!("BC-4 p=5 beam W={} MPR={} rerank_only={}", beam_w, mpr, rerank_only);
    if let Ok(sock) = std::env::var("RESNET_SOCK") {
        let pimc_w: usize = std::env::var("PIMC_W").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
        let pimc_h: usize = std::env::var("PIMC_H").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
        let pimc_b: usize = std::env::var("PIMC_B").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let pimc_k: usize = std::env::var("PIMC_K").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
        let pimc_roots: usize = std::env::var("PIMC_ROOTS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let pimc_cvar: i64 = std::env::var("PIMC_CVAR").ok().and_then(|s| s.parse().ok()).unwrap_or(25);
        let blend_pct: i64 = std::env::var("RESNET_BLEND_PCT").ok().and_then(|s| s.parse().ok()).unwrap_or(80);
        cfg.root_pimc_prescreen_worlds = 0;
        cfg.root_pimc_roots = pimc_roots;
        cfg.root_pimc_worlds = pimc_w;
        cfg.root_pimc_horizon = pimc_h;
        cfg.root_pimc_width = pimc_b;
        cfg.root_pimc_margin = 400;
        cfg.root_pimc_cvar_pct = pimc_cvar;
        cfg.root_pimc_mlp_rerank_k = pimc_k;
        cfg.resnet_sock = Some(sock);
        cfg.resnet_blend_pct = blend_pct;
        policy_desc = format!(
            "ResNet p=5 PIMC W={} H={} B={} K={} R={} CVaR={:+} a={}%",
            pimc_w, pimc_h, pimc_b, pimc_k, pimc_roots, pimc_cvar, blend_pct
        );
    }

    eprintln!(
        "CRN Legal Full-Rollout Audit: {} sampled decs (from {} eligible, rem_g in {}..={}), M={} CRN worlds, {} (high_leverage={})",
        dec_tasks.len(),
        eligible_total,
        min_rem_g,
        max_rem_g,
        m_worlds,
        policy_desc,
        high_leverage
    );

    let total_tasks = dec_tasks.len() * m_worlds;
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(total_tasks.max(1));
    let next_task = std::sync::atomic::AtomicUsize::new(0);
    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    let log_step = (total_tasks / 10).max(1);

    // Per (di, w): (c0, top0, Vec<(ck, topk)>)
    let mut world_res: Vec<Vec<(f64, bool, Vec<(f64, bool)>)>> =
        vec![vec![(0.0, false, Vec::new()); m_worlds]; dec_tasks.len()];

    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| {
                let mut ai = FastAI::new(cfg.clone());
                let fst = FastShapeTable::new_srs();
                let mut local_out: Vec<(usize, usize, f64, bool, Vec<(f64, bool)>)> = Vec::new();
                loop {
                    let ti = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ti >= total_tasks {
                        break;
                    }
                    let di = ti / m_worlds;
                    let w = ti % m_worlds;
                    let dt = &dec_tasks[di];
                    let dec = &dt.dec;
                    let best = &dec.cands[dt.best_i];
                    let (c0_u, top0) = rollout_from_cand(
                        best,
                        &dt.worlds_pieces[w],
                        &dt.worlds_holes[w],
                        &mut ai,
                        &fst,
                    );
                    let mut alts_out = Vec::with_capacity(dt.alt_indices.len());
                    for &ai_idx in &dt.alt_indices {
                        let (ck_u, topk) = rollout_from_cand(
                            &dec.cands[ai_idx],
                            &dt.worlds_pieces[w],
                            &dt.worlds_holes[w],
                            &mut ai,
                            &fst,
                        );
                        alts_out.push((ck_u as f64, topk));
                    }
                    let done = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if done == total_tasks || done % log_step == 0 {
                        let el = t0.elapsed().as_secs_f64();
                        let eta = el * (total_tasks - done) as f64 / done as f64;
                        eprintln!(
                            "  [progress] {}/{} world-tasks done ({:.1}s elapsed, ETA {:.0}s)",
                            done, total_tasks, el, eta
                        );
                    }
                    local_out.push((di, w, c0_u as f64, top0, alts_out));
                }
                local_out
            }));
        }
        for h in handles {
            for (di, w, c0, top0, alts) in h.join().unwrap() {
                world_res[di][w] = (c0, top0, alts);
            }
        }
    });

    let mut per_dec_pairs: Vec<Vec<PairResult>> = vec![Vec::new(); dec_tasks.len()];
    let mut cf_out_records: Vec<u8> = Vec::new();
    let mut cf_saved_decs: u32 = 0;

    for di in 0..dec_tasks.len() {
        let dt = &dec_tasks[di];
        let dec = &dt.dec;
        let best = &dec.cands[dt.best_i];
        let m_f = m_worlds as f64;
        let top0: usize = world_res[di].iter().filter(|x| x.1).count();
        let c0_mean: f64 = world_res[di].iter().map(|x| x.0).sum::<f64>() / m_f;
        let mut all_clean = top0 == 0;
        let mut alt_stats: Vec<(usize, f64, f64)> = Vec::with_capacity(dt.alt_indices.len());
        for (slot, &ai_idx) in dt.alt_indices.iter().enumerate() {
            let alt = &dec.cands[ai_idx];
            let dv_search = (alt.v_search - best.v_search) as f64;
            let mut diffs = Vec::with_capacity(m_worlds);
            let mut ck_sum = 0.0;
            let mut topk = 0usize;
            for w in 0..m_worlds {
                let c0 = world_res[di][w].0;
                let (ck, tk) = world_res[di][w].2[slot];
                ck_sum += ck;
                diffs.push(ck - c0);
                if tk {
                    topk += 1;
                }
            }
            if topk > 0 {
                all_clean = false;
            }
            let dc_mean = diffs.iter().sum::<f64>() / m_f;
            let var = if m_worlds > 1 {
                diffs
                    .iter()
                    .map(|&d| (d - dc_mean).powi(2))
                    .sum::<f64>()
                    / (m_f - 1.0)
            } else {
                0.0
            };
            let dc_se = (var / m_f).sqrt();
            let ck_mean = ck_sum / m_f;
            alt_stats.push((ai_idx, ck_mean, dc_se));
            per_dec_pairs[di].push(PairResult {
                rem_g: best.rem_g,
                dv_search,
                dc_true: dc_mean,
                dc_se,
                c0_mean,
                _ck_mean: ck_mean,
                ds0: best.ds,
                dsk: alt.ds,
                top0,
                topk,
            });
        }
        if dump_cf_bin.is_some() && all_clean && !alt_stats.is_empty() {
            // BFCF0001 decision record: <I H B B> + (1 + n_alts) * (raw44 + c_mean:f32 + dc_se:f32 + v_search:f32)
            let n_cands = (1 + alt_stats.len()) as u8;
            cf_out_records.extend_from_slice(&dec.seed.to_le_bytes());
            cf_out_records.extend_from_slice(&dec.step.to_le_bytes());
            cf_out_records.push(n_cands);
            cf_out_records.push(dt.bucket_flag);
            // Cand 0 (Champion a_0)
            cf_out_records.extend_from_slice(&best.raw44);
            cf_out_records.extend_from_slice(&(c0_mean as f32).to_le_bytes());
            cf_out_records.extend_from_slice(&0.0f32.to_le_bytes());
            cf_out_records.extend_from_slice(&best.v_search.to_le_bytes());
            // Contrasting candidates
            for &(ai_idx, ck_mean, dc_se) in &alt_stats {
                let alt = &dec.cands[ai_idx];
                cf_out_records.extend_from_slice(&alt.raw44);
                cf_out_records.extend_from_slice(&(ck_mean as f32).to_le_bytes());
                cf_out_records.extend_from_slice(&(dc_se as f32).to_le_bytes());
                cf_out_records.extend_from_slice(&alt.v_search.to_le_bytes());
            }
            cf_saved_decs += 1;
        }
    }

    if let Some(ref cf_path) = dump_cf_bin {
        if let Some(parent) = std::path::Path::new(cf_path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let mut out = Vec::with_capacity(16 + cf_out_records.len());
        out.extend_from_slice(b"BFCF0001");
        out.extend_from_slice(&cf_saved_decs.to_le_bytes());
        out.extend_from_slice(&(m_worlds as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&cf_out_records);
        std::fs::write(cf_path, &out).expect("write DUMP_CF_BIN");
        println!(
            "DUMP_CF_BIN: saved {} clean 0-topout CRN decisions (M={}) -> {} ({:.1} KB)",
            cf_saved_decs,
            m_worlds,
            cf_path,
            out.len() as f64 / 1024.0
        );
    }

    let all_pairs: Vec<&PairResult> = per_dec_pairs.iter().flat_map(|v| v.iter()).collect();
    let clean_pairs: Vec<&PairResult> = all_pairs
        .iter()
        .copied()
        .filter(|p| p.top0 == 0 && p.topk == 0)
        .collect();
    let total_tops: usize = all_pairs.iter().map(|p| p.top0 + p.topk).sum();
    let total_rollouts = dec_tasks.len() * m_worlds + all_pairs.len() * m_worlds;

    let dv_all: Vec<f64> = clean_pairs.iter().map(|p| p.dv_search).collect();
    let dc_all: Vec<f64> = clean_pairs.iter().map(|p| p.dc_true).collect();
    let (r, slope, intercept) = pearson_r(&dv_all, &dc_all);
    let rho = spearman_rho(&dv_all, &dc_all);
    let mae_raw = dv_all
        .iter()
        .zip(dc_all.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / clean_pairs.len().max(1) as f64;
    let mae_cal = dv_all
        .iter()
        .zip(dc_all.iter())
        .map(|(a, b)| (slope * a + intercept - b).abs())
        .sum::<f64>()
        / clean_pairs.len().max(1) as f64;
    let mean_c0 = clean_pairs.iter().map(|p| p.c0_mean).sum::<f64>()
        / clean_pairs.len().max(1) as f64;
    let mean_rem_g = clean_pairs.iter().map(|p| p.rem_g as f64).sum::<f64>()
        / clean_pairs.len().max(1) as f64;

    println!("\n=== CRN Legal Full-Rollout Calibration Audit ({:.1}s) ===", t0.elapsed().as_secs_f64());
    println!(
        "Sampled: {} decs, {} pairs ({} clean 0-topout, {} total rollouts, {} topouts)",
        dec_tasks.len(),
        all_pairs.len(),
        clean_pairs.len(),
        total_rollouts,
        total_tops
    );
    println!(
        "Rollout policy strength: mean_rem_g={:.1}, mean_C(a_0)={:.2} pcs ({:.3} pcs/g)",
        mean_rem_g,
        mean_c0,
        mean_c0 / mean_rem_g.max(1.0)
    );
    println!(
        "Overall (clean pairs): Pearson r={:+.3}, Spearman rho={:+.3} | OLS: dC = {:+.3} * dV {:+.3} | MAE(raw)={:.2}, MAE(cal)={:.2}",
        r, rho, slope, intercept, mae_raw, mae_cal
    );

    println!("\n--- By |dV_8ply| Magnitude ---");
    summarize_bucket("ALL clean pairs", &clean_pairs);
    summarize_bucket(
        "dV in [0.0, 0.5)",
        &clean_pairs.iter().copied().filter(|p| p.dv_search < 0.5).collect::<Vec<_>>(),
    );
    summarize_bucket(
        "dV in [0.5, 1.5)",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.dv_search >= 0.5 && p.dv_search < 1.5)
            .collect::<Vec<_>>(),
    );
    summarize_bucket(
        "dV in [1.5, 3.0)",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.dv_search >= 1.5 && p.dv_search < 3.0)
            .collect::<Vec<_>>(),
    );
    summarize_bucket(
        "dV >= 3.0",
        &clean_pairs.iter().copied().filter(|p| p.dv_search >= 3.0).collect::<Vec<_>>(),
    );

    println!("\n--- By Downstack Contrast (ds0 vs dsk) ---");
    summarize_bucket(
        "a0:ds>0 vs ak:ds==0",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.ds0 > 0 && p.dsk == 0)
            .collect::<Vec<_>>(),
    );
    summarize_bucket(
        "a0:ds==0 vs ak:ds>0",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.ds0 == 0 && p.dsk > 0)
            .collect::<Vec<_>>(),
    );
    summarize_bucket(
        "both ds>0",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.ds0 > 0 && p.dsk > 0)
            .collect::<Vec<_>>(),
    );
    summarize_bucket(
        "both ds==0",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.ds0 == 0 && p.dsk == 0)
            .collect::<Vec<_>>(),
    );

    println!("\n--- By Game Phase (rem_g) ---");
    summarize_bucket(
        "Early (rem_g >= 60)",
        &clean_pairs.iter().copied().filter(|p| p.rem_g >= 60).collect::<Vec<_>>(),
    );
    summarize_bucket(
        "Mid   (35 <= rem_g < 60)",
        &clean_pairs
            .iter()
            .copied()
            .filter(|p| p.rem_g >= 35 && p.rem_g < 60)
            .collect::<Vec<_>>(),
    );
    summarize_bucket(
        "Late  (rem_g < 35)",
        &clean_pairs.iter().copied().filter(|p| p.rem_g < 35).collect::<Vec<_>>(),
    );
}
