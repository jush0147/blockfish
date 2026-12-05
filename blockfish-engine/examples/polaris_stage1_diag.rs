use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastShapeTable},
        BagTracker, BeamConfig, FastAI, GameContext, Snapshot, SpatialValueModel,
    },
    BasicMatrix, Color,
};
use serde::Deserialize;
use std::convert::TryFrom;
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
struct CompactGame {
    id: u64,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
    moves: Vec<[u8; 6]>,
    #[serde(default)]
    overrides: Vec<(u16, u8, u8, Vec<u16>)>,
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

fn board_after_key(
    b: &FastBoard,
    held: Option<u8>,
    lines: u8,
    ds: u8,
) -> ([u16; 16], u8, u8, Option<u8>, u8, u8) {
    let mut rows16 = [0u16; 16];
    for r in 0..16.min(b.rows as usize) {
        rows16[r] = b.data[r] & 0x3FF;
    }
    (rows16, b.rows, b.garbage_rows, held, lines, ds)
}

/// Returns `(blocks_over_h1, is_narrow_chute, enclosed_holes, cells_above)`.
fn geom_metrics(b: &FastBoard) -> (usize, bool, usize, usize) {
    let g = b.garbage_rows as usize;
    let mut cells_above = 0usize;
    let mut col_h = [0usize; 10];
    for r in 0..b.rows as usize {
        let row = b.data[r] & 0x3FF;
        if r >= g {
            cells_above += row.count_ones() as usize;
        }
        for c in 0..10 {
            if (row & (1u16 << c)) != 0 {
                col_h[c] = r + 1;
            }
        }
    }
    let mut enclosed = 0usize;
    for c in 0..10 {
        let top = col_h[c];
        if top > g {
            for r in g..top.saturating_sub(1) {
                if (b.data[r] & (1u16 << c)) == 0 {
                    enclosed += 1;
                }
            }
        }
    }
    if g == 0 {
        return (0, false, enclosed, cells_above);
    }
    let h1 = (!b.data[g - 1] & 0x3FF).trailing_zeros() as usize;
    if h1 >= 10 {
        return (0, false, enclosed, cells_above);
    }
    let mut blocks_over = 0usize;
    for r in g..b.rows as usize {
        if (b.data[r] & (1u16 << h1)) != 0 {
            blocks_over += 1;
        }
    }
    let lh = if h1 == 0 { 99 } else { col_h[h1 - 1].saturating_sub(g) };
    let rh = if h1 == 9 { 99 } else { col_h[h1 + 1].saturating_sub(g) };
    let is_nar = blocks_over == 0 && lh.min(rh) >= 1;
    (blocks_over, is_nar, enclosed, cells_above)
}

#[derive(Clone)]
struct DiagState {
    b_before: FastBoard,
    rem_before: u16,
    held_before: Option<u8>,
    cur0: u8,
    vis_colors: Vec<Color>,
    bag_mask: u8,
    b_pol_after: FastBoard,
    ds_p: u8,
    pol_akey: ([u16; 16], u8, u8, Option<u8>, u8, u8),
}

#[derive(Default)]
struct StateResult {
    valid: bool,
    agree_top1: bool,
    in_pimc: bool,
    pol_rank: usize, // 1-indexed if in_pimc, 0 otherwise
    dv_8ply: f64,
    ds_p: u8,
    ds_ch: u8,
    enc_p: usize,
    enc_ch: usize,
    nar_p: bool,
    nar_ch: bool,
    cov_p: bool,
    cov_ch: bool,
    cells_p: usize,
    cells_ch: usize,
}

fn main() {
    let t0 = Instant::now();
    let fst = FastShapeTable::new_srs();
    let sm = Arc::new(
        SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load spatial_bc4"),
    );

    let max_states: usize = std::env::var("MAX_STATES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);

    let mut cfg = BeamConfig::default();
    cfg.spatial_model = Some(sm);
    cfg.spatial_rerank_only = false;
    cfg.beam_width = 80;
    cfg.max_per_root = 16;
    cfg.rollout_horizon = 0;
    cfg.rollout_samples = 1;
    cfg.pimc_worlds = 0;
    cfg.root_pimc_worlds = 0;

    let mut mode_label = "Stage-1 BC-4 only".to_string();
    let use_resnet = if let Ok(sock) = std::env::var("RESNET_SOCK") {
        let pimc_w: usize = std::env::var("PIMC_W").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let pimc_h: usize = std::env::var("PIMC_H").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let pimc_b: usize = std::env::var("PIMC_B").ok().and_then(|s| s.parse().ok()).unwrap_or(28);
        let pimc_k: usize = std::env::var("PIMC_K").ok().and_then(|s| s.parse().ok()).unwrap_or(56);
        let pimc_cvar: i64 = std::env::var("PIMC_CVAR").ok().and_then(|s| s.parse().ok()).unwrap_or(25);
        let blend_pct: i64 = std::env::var("RESNET_BLEND_PCT").ok().and_then(|s| s.parse().ok()).unwrap_or(80);
        cfg.root_pimc_prescreen_worlds = 0;
        cfg.root_pimc_roots = 12;
        cfg.root_pimc_worlds = pimc_w;
        cfg.root_pimc_horizon = pimc_h;
        cfg.root_pimc_width = pimc_b;
        cfg.root_pimc_margin = 400;
        cfg.root_pimc_cvar_pct = pimc_cvar;
        cfg.root_pimc_mlp_rerank_k = pimc_k;
        cfg.resnet_sock = Some(sock);
        cfg.resnet_blend_pct = blend_pct;
        mode_label = format!(
            "ResNet PIMC W={} H={} B={} K={} CVaR={:+} a={}%",
            pimc_w, pimc_h, pimc_b, pimc_k, pimc_cvar, blend_pct
        );
        true
    } else {
        false
    };

    let raw = std::fs::read_to_string("scripts/polaris195_compact.json").expect("read polaris195");
    let games: Vec<CompactGame> = serde_json::from_str(&raw).expect("parse json");
    let elite: Vec<&CompactGame> = games
        .iter()
        .filter(|g| g.moves.len() <= 175 && g.overrides.is_empty())
        .collect();

    // Collect all eligible Mid+Late (rem_g 15..=67) states from Polaris Elite, then stride-sample `max_states`.
    let mut all_states: Vec<DiagState> = Vec::new();
    for g in &elite {
        let _ = g.id;
        let pieces: Vec<u8> = g
            .pieces
            .chars()
            .map(|ch| color_to_idx(Color::try_from(ch).unwrap()) as u8)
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

            let vis_colors: Vec<Color> = (0..6)
                .filter_map(|k| pieces.get(q_before + k).map(|&p| idx_to_color(p as usize)))
                .collect();
            let bag_mask = bt.observe(held_before.map(|h| idx_to_color(h as usize)), &vis_colors);

            let o = &fst.shapes[color_idx as usize].orients[rot as usize];
            let (lines_p, ds_p, _) = b.place_and_sift(o, norm_i, norm_j);
            rem_g = rem_g.saturating_sub(ds_p as u16);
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
            let b_pol_after = b;
            let pol_akey = board_after_key(&b_pol_after, held, lines_p, ds_p);

            if rem_before >= 15 && rem_before <= 67 && vis_colors.len() == 6 {
                all_states.push(DiagState {
                    b_before,
                    rem_before,
                    held_before,
                    cur0: pieces[q_before],
                    vis_colors,
                    bag_mask,
                    b_pol_after,
                    ds_p,
                    pol_akey,
                });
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
        }
    }

    let stride = (all_states.len() / max_states.max(1)).max(1);
    let sampled: Vec<DiagState> = (0..max_states.min(all_states.len()))
        .map(|i| all_states[(i * stride).min(all_states.len() - 1)].clone())
        .collect();

    eprintln!(
        "Polaris Elite Mid+Late Diagnosis: {} sampled states (from {} eligible) | {}",
        sampled.len(),
        all_states.len(),
        mode_label
    );

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(sampled.len().max(1));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    let log_step = (sampled.len() / 5).max(1);
    let mut results: Vec<StateResult> = (0..sampled.len()).map(|_| StateResult::default()).collect();

    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| {
                let mut ai = FastAI::new(cfg.clone());
                let fst_t = FastShapeTable::new_srs();
                let mut local = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= sampled.len() {
                        break;
                    }
                    let s = &sampled[i];
                    let snap = Snapshot {
                        hold: s.held_before.map(|h| idx_to_color(h as usize)),
                        queue: s.vis_colors.clone(),
                        matrix: fastboard_to_basic_matrix(&s.b_before),
                    };
                    let ctx = GameContext {
                        garbage_rows: Some(s.b_before.garbage_rows as u16),
                        remaining_garbage: Some(s.rem_before),
                        next_bag_mask: Some(s.bag_mask),
                    };
                    let mut sr = StateResult::default();
                    if let Some(res) = ai.best_move_with_ctx(&snap, ctx) {
                        sr.valid = true;
                        let fp = res.best_place;
                        let mut b_ch = s.b_before;
                        let o_ch = &fst_t.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (l_ch, ds_ch, _) = b_ch.place_and_sift(o_ch, fp.norm_i, fp.norm_j);
                        let h_ch = if fp.did_hold { Some(s.cur0) } else { s.held_before };
                        let ch_akey = board_after_key(&b_ch, h_ch, l_ch, ds_ch);

                        sr.agree_top1 = ch_akey == s.pol_akey;
                        sr.ds_p = s.ds_p;
                        sr.ds_ch = ds_ch;
                        let (cov_p, nar_p, enc_p, cells_p) = geom_metrics(&s.b_pol_after);
                        let (cov_c, nar_c, enc_c, cells_c) = geom_metrics(&b_ch);
                        sr.enc_p = enc_p;
                        sr.enc_ch = enc_c;
                        sr.nar_p = nar_p;
                        sr.nar_ch = nar_c;
                        sr.cov_p = cov_p > 0;
                        sr.cov_ch = cov_c > 0;
                        sr.cells_p = cells_p;
                        sr.cells_ch = cells_c;

                        let list: Vec<_> = if use_resnet {
                            ai.last_pimc_reranked().to_vec()
                        } else {
                            ai.last_stage1_candidates()
                        };
                        if !list.is_empty() {
                            let best_sc = list[0].1;
                            for (ri, &(rfp, rsc)) in list.iter().enumerate() {
                                let mut b2 = s.b_before;
                                let o2 = &fst_t.shapes[rfp.color_idx as usize].orients[rfp.tf.2 as usize];
                                let (l2, ds2, _) = b2.place_and_sift(o2, rfp.norm_i, rfp.norm_j);
                                let h2 = if rfp.did_hold { Some(s.cur0) } else { s.held_before };
                                if board_after_key(&b2, h2, l2, ds2) == s.pol_akey {
                                    sr.in_pimc = true;
                                    sr.pol_rank = ri + 1;
                                    sr.dv_8ply = (rsc - best_sc) as f64 * 0.01;
                                    break;
                                }
                            }
                        }
                    }
                    let d = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if d == sampled.len() || d % log_step == 0 {
                        eprintln!("  [progress] {}/{} ({:.1}s)", d, sampled.len(), t0.elapsed().as_secs_f64());
                    }
                    local.push((i, sr));
                }
                local
            }));
        }
        for h in handles {
            for (i, sr) in h.join().unwrap() {
                results[i] = sr;
            }
        }
    });

    let valid: Vec<&StateResult> = results.iter().filter(|r| r.valid).collect();
    let n = valid.len().max(1) as f64;
    let agree = valid.iter().filter(|r| r.agree_top1).count();
    let in_pimc = valid.iter().filter(|r| r.in_pimc).count();
    let r2 = valid.iter().filter(|r| r.pol_rank == 2).count();
    let r3_5 = valid.iter().filter(|r| r.pol_rank >= 3 && r.pol_rank <= 5).count();
    let r6p = valid.iter().filter(|r| r.pol_rank >= 6).count();

    let dis: Vec<&StateResult> = valid.iter().copied().filter(|r| !r.agree_top1).collect();
    let df = dis.len().max(1) as f64;
    let dis_in_pimc: Vec<&StateResult> = dis.iter().copied().filter(|r| r.in_pimc).collect();
    let mean_dv = dis_in_pimc.iter().map(|r| r.dv_8ply).sum::<f64>() / dis_in_pimc.len().max(1) as f64;

    let pol_ds_ch_0 = dis.iter().filter(|r| r.ds_p > 0 && r.ds_ch == 0).count();
    let pol_0_ch_ds = dis.iter().filter(|r| r.ds_p == 0 && r.ds_ch > 0).count();
    let both_0ds = dis.iter().filter(|r| r.ds_p == 0 && r.ds_ch == 0).count();
    let both_ds = dis.iter().filter(|r| r.ds_p > 0 && r.ds_ch > 0).count();

    let enc_p = dis.iter().map(|r| r.enc_p as f64).sum::<f64>() / df;
    let enc_c = dis.iter().map(|r| r.enc_ch as f64).sum::<f64>() / df;
    let nar_p = 100.0 * dis.iter().filter(|r| r.nar_p).count() as f64 / df;
    let nar_c = 100.0 * dis.iter().filter(|r| r.nar_ch).count() as f64 / df;
    let cov_p = 100.0 * dis.iter().filter(|r| r.cov_p).count() as f64 / df;
    let cov_c = 100.0 * dis.iter().filter(|r| r.cov_ch).count() as f64 / df;
    let cells_p = dis.iter().map(|r| r.cells_p as f64).sum::<f64>() / df;
    let cells_c = dis.iter().map(|r| r.cells_ch as f64).sum::<f64>() / df;

    println!("\n=== Polaris Elite Mid+Late Diagnosis: {} ({:.1}s) ===", mode_label, t0.elapsed().as_secs_f64());
    println!("  States={} | Top-1 agree={}/{} ({:5.1}%) | a_polaris in PIMC={}/{} ({:5.1}%)",
        valid.len(), agree, valid.len(), 100.0 * agree as f64 / n, in_pimc, valid.len(), 100.0 * in_pimc as f64 / n);
    println!("  Disagreements={} | PIMC rank: #2={}, #3-5={}, #6+={}, pruned={} | mean dV(in_pimc)={:+.2}",
        dis.len(), r2, r3_5, r6p, dis.len().saturating_sub(dis_in_pimc.len()), mean_dv);
    println!("  ds contrast: both_0ds={} ({:.1}%), both_ds={} ({:.1}%), pol_ds/ch_0={} ({:.1}%), pol_0/ch_ds={} ({:.1}%)",
        both_0ds, 100.0 * both_0ds as f64 / df,
        both_ds, 100.0 * both_ds as f64 / df,
        pol_ds_ch_0, 100.0 * pol_ds_ch_0 as f64 / df,
        pol_0_ch_ds, 100.0 * pol_0_ch_ds as f64 / df);
    println!("  Geometry on Disagreements (Polaris vs AI):");
    println!("    enc_h      : Pol={:.3} vs AI={:.3} (delta={:+.3})", enc_p, enc_c, enc_c - enc_p);
    println!("    nar%       : Pol={:.1}% vs AI={:.1}% (delta={:+.1}%)", nar_p, nar_c, nar_c - nar_p);
    println!("    cov%       : Pol={:.1}% vs AI={:.1}% (delta={:+.1}%)", cov_p, cov_c, cov_c - cov_p);
    println!("    stack_cells: Pol={:.2} vs AI={:.2} (delta={:+.2})", cells_p, cells_c, cells_c - cells_p);
}
