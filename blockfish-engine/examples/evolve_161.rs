use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{BagTracker, GameContext, IsMctsConfig, IsMctsSearcher, SpatialValueModel},
    Input, StackerExt as _,
};
use std::sync::Arc;
use std::time::Instant;

/// 32 surgical strategic dense features controlling downstacking aggressiveness,
/// stack conservation, hole-cover aversion, and alignment with active garbage holes.
const STRATEGIC_DENSE: [usize; 32] = [
    0,  // rem_garbage
    3,  // stack_cells
    4,  // stack_cells_row_g
    5,  // stack_cells_above1
    6,  // stack_cells_above2
    7,  // upper_cells
    18, // max_stack_h
    20, // stack_h_sq
    21, // stack_over2_sq
    23, // covered_holes
    25, // blocks_over_holes
    27, // bottom_covered_holes
    28, // h1_blocks
    30, // h1_empty_blocking
    31, // h1_narrow_1
    32, // h1_narrow_2plus
    33, // h1_fit_cnt
    34, // hand_fits_h1
    36, // h2_blocks
    37, // h2_empty_blocking
    42, // h3_blocks
    45, // cells_to_uncover_h1
    46, // cells_to_uncover_h12
    47, // bumpiness
    49, // row_transitions
    50, // col_transitions
    51, // i_dep_depth
    56, // near_full_9
    58, // row_g_9_aligned
    60, // row_g_clearable_with_h1
    61, // clean_skim_rows
    62, // parity_diff
];

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

#[derive(Clone, Copy)]
struct GameRes {
    pieces: usize,
    nds: usize,
    topout: bool,
}

fn garbage_rows(stacker: &Stacker) -> u16 {
    let mut max_g = 0u16;
    let mut any_g = false;
    for ((r, _), cc) in stacker.matrix() {
        if cc == 'G' {
            any_g = true;
            max_g = max_g.max(r + 1);
        }
    }
    if any_g {
        max_g
    } else {
        0
    }
}

fn play_legal_ismcts(seed: u64, cfg: &IsMctsConfig) -> GameRes {
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = IsMctsSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();

    let mut ds_total = 0usize;
    let mut nds_total = 0usize;
    let mut moves = 0usize;
    while ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = match stacker.snapshot() {
            Some(s) => s,
            None => break,
        };
        assert!(snap.queue.len() <= 6, "illegal preview length");
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
        let ctx = GameContext {
            garbage_rows: Some(g_rows),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(bag_mask),
        };
        let res = searcher.search_with_ctx(&snap, ctx, cfg);
        if res.inputs.is_empty() {
            break;
        }
        let mut inputs = res.inputs;
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        ds_total += ds;
        nds_total += lines.saturating_sub(ds);
        moves += 1;
        if moves >= 320 {
            break;
        }
    }
    let topout = ds_total < 100;
    GameRes {
        pieces: moves,
        nds: nds_total,
        topout,
    }
}

fn eval_seeds_parallel(
    mdl: &SpatialValueModel,
    seeds: &[u64],
    sims: usize,
    step_cost_cp: f64,
    risk_beta: f64,
) -> Vec<GameRes> {
    let mut m = mdl.clone();
    m.prepare_fast();
    let mut cfg = IsMctsConfig::default();
    cfg.spatial_model = Some(Arc::new(m));
    cfg.simulations = sims;
    cfg.max_depth = 12;
    cfg.split_tail_preview = false;
    cfg.steady_g4 = true;
    cfg.use_endgame_solver = true;
    cfg.use_transposition = true;
    cfg.dag_propagate_parents = true;
    cfg.cpw_alpha = 0.0;
    cfg.step_cost_cp = step_cost_cp;
    cfg.risk_beta = risk_beta;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(seeds.len().max(1));
    let chunk_sz = (seeds.len() + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        let hs: Vec<_> = seeds
            .chunks(chunk_sz)
            .map(|sl| {
                let c_ref = &cfg;
                sc.spawn(move || {
                    sl.iter()
                        .map(|&s| play_legal_ismcts(s, c_ref))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Computes scalar loss to MINIMIZE.
/// - `tail_mode=true`: topout penalty = 215.0 (allows controlled risk-taking),
///   loss = 0.40 * mean + 0.60 * best_quartile_mean (pushes BOTH mean & lower tail toward <=161).
/// - `tail_mode=false`: topout penalty = 280.0, loss = mean.
fn compute_loss(res: &[GameRes], tail_mode: bool) -> f64 {
    let top_pen = if tail_mode { 215.0 } else { 280.0 };
    let mut scores: Vec<f64> = res
        .iter()
        .map(|r| if r.topout { top_pen } else { r.pieces as f64 })
        .collect();
    let mean = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
    if !tail_mode {
        return mean;
    }
    scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q_k = (scores.len() / 4).max(1);
    let best_q = scores[..q_k].iter().sum::<f64>() / q_k as f64;
    0.40 * mean + 0.60 * best_q
}

fn summarize_val(tag: &str, res: &[GameRes], tail_mode: bool, wall_s: f64) -> f64 {
    let n = res.len();
    let top_cnt = res.iter().filter(|r| r.topout).count();
    let mut ok: Vec<usize> = res.iter().filter(|r| !r.topout).map(|r| r.pieces).collect();
    ok.sort_unstable();
    let loss = compute_loss(res, tail_mode);
    if ok.is_empty() {
        println!(
            "  [{tag}] ALL TOPOUT ({top_cnt}/{n}) loss={loss:.2} wall={wall_s:.1}s"
        );
        return loss;
    }
    let mean = ok.iter().sum::<usize>() as f64 / ok.len() as f64;
    let nds_m = res
        .iter()
        .filter(|r| !r.topout)
        .map(|r| r.nds)
        .sum::<usize>() as f64
        / ok.len() as f64;
    let min_p = ok[0];
    let p10 = ok[(ok.len() / 10).min(ok.len() - 1)];
    let p25 = ok[(ok.len() / 4).min(ok.len() - 1)];
    let p50 = ok[ok.len() / 2];
    let sd = (ok
        .iter()
        .map(|&x| (x as f64 - mean).powi(2))
        .sum::<f64>()
        / ok.len() as f64)
        .sqrt();
    println!(
        "  [{tag}] ok={}/{n} top={:.1}% mean={mean:.2} nds={nds_m:.2} | min={min_p} P10={p10} P25={p25} P50={p50} SD={sd:.2} | loss={loss:.2} wall={wall_s:.1}s",
        ok.len(),
        100.0 * top_cnt as f64 / n as f64
    );
    loss
}

fn extract_theta(mdl: &SpatialValueModel, n_w3: usize) -> Vec<f32> {
    let mut th = Vec::with_capacity(STRATEGIC_DENSE.len() + n_w3);
    for &idx in &STRATEGIC_DENSE {
        th.push(mdl.lin_dense[idx]);
    }
    for j in 0..n_w3 {
        th.push(mdl.w3[j]);
    }
    th
}

fn apply_theta(base: &SpatialValueModel, th: &[f32], n_w3: usize) -> SpatialValueModel {
    let mut m = base.clone();
    for (k, &idx) in STRATEGIC_DENSE.iter().enumerate() {
        m.lin_dense[idx] = th[k];
    }
    for j in 0..n_w3 {
        m.w3[j] = th[STRATEGIC_DENSE.len() + j];
    }
    m
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "models/spatial_bc4.txt".to_string());
    let out_path = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "models/spatial_evolve161.txt".to_string());
    let gens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    let pop_pairs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
    let batch_seeds: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
    let sims: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(300);
    let obj_str = args.get(7).map(|s| s.as_str()).unwrap_or("tail");
    let step_cost_cp: f64 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(100.0);
    let risk_beta: f64 = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let tail_mode = obj_str == "tail";

    let base_mdl = SpatialValueModel::load_from_file(&base_path).expect("load base model");
    let n_w3 = base_mdl.active_h2;
    let dim = STRATEGIC_DENSE.len() + n_w3;
    let theta0 = extract_theta(&base_mdl, n_w3);

    // Per-parameter scale so large-magnitude weights (e.g. rem_garbage ~ 100) and small weights
    // (e.g. upper_cells ~ 0.5) receive proportional ES perturbations.
    let scales: Vec<f32> = theta0
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let floor = if i < STRATEGIC_DENSE.len() { 0.35 } else { 0.25 };
            v.abs().max(floor)
        })
        .collect();

    let mut theta = theta0.clone();
    let mut adam_m = vec![0.0f64; dim];
    let mut adam_v = vec![0.0f64; dim];
    let sigma = 0.12f32;
    let lr = 0.04f64;

    let dev20: Vec<u64> = (30001..=30020).collect();

    println!(
        "=== evolve_161: Direct Antithetic ES on Legal p=5 SO-ISMCTS ===\n\
         Base: {base_path} -> Out: {out_path}\n\
         dim={dim} (32 dense + {n_w3} w3) | gens={gens} | pairs={pop_pairs} | batch={batch_seeds} | sims={sims}\n\
         obj={obj_str} | step_cost={step_cost_cp:.1} | risk_beta={risk_beta:+.4} | sigma={sigma} | lr={lr}"
    );

    let t0 = Instant::now();
    let base_val_res = eval_seeds_parallel(&base_mdl, &dev20, 400, step_cost_cp, risk_beta);
    let mut best_val_loss = summarize_val("Gen 0 BASE dev20@s400", &base_val_res, tail_mode, t0.elapsed().as_secs_f64());
    let mut best_theta = theta.clone();

    let mut rng = Rng64(0x161_BEEF_CAFE_2026);

    for g in 1..=gens {
        let tg = Instant::now();
        // Rotating train batch strictly in 50001..=59999 (disjoint from val8/dev20/test20)
        let start_s = 50001 + ((g as u64 - 1) * (batch_seeds as u64)) % 9000;
        let train_seeds: Vec<u64> = (start_s..(start_s + batch_seeds as u64)).collect();

        let mut eps_list: Vec<Vec<f32>> = Vec::with_capacity(pop_pairs);
        let mut diffs: Vec<f64> = Vec::with_capacity(pop_pairs);
        let mut sum_pos = 0.0f64;
        let mut sum_neg = 0.0f64;

        for _p in 0..pop_pairs {
            let eps: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
            let mut th_pos = vec![0.0f32; dim];
            let mut th_neg = vec![0.0f32; dim];
            for i in 0..dim {
                let d = sigma * scales[i] * eps[i];
                th_pos[i] = theta[i] + d;
                th_neg[i] = theta[i] - d;
            }
            let m_pos = apply_theta(&base_mdl, &th_pos, n_w3);
            let m_neg = apply_theta(&base_mdl, &th_neg, n_w3);
            let r_pos = eval_seeds_parallel(&m_pos, &train_seeds, sims, step_cost_cp, risk_beta);
            let r_neg = eval_seeds_parallel(&m_neg, &train_seeds, sims, step_cost_cp, risk_beta);
            let l_pos = compute_loss(&r_pos, tail_mode);
            let l_neg = compute_loss(&r_neg, tail_mode);
            sum_pos += l_pos;
            sum_neg += l_neg;
            // Fitness = -Loss => we want to move toward lower loss
            diffs.push(l_neg - l_pos);
            eps_list.push(eps);
        }

        // Normalize pair differences (unit RMS) for stable Adam step
        let rms = (diffs.iter().map(|d| d * d).sum::<f64>() / pop_pairs.max(1) as f64)
            .sqrt()
            .max(1e-6);
        let mut grad = vec![0.0f64; dim];
        for p in 0..pop_pairs {
            let w = diffs[p] / rms;
            for i in 0..dim {
                grad[i] += w * (eps_list[p][i] as f64);
            }
        }
        let inv_p = 1.0 / (pop_pairs as f64);
        let b1 = 0.8f64;
        let b2 = 0.99f64;
        let t_f = g as f64;
        let mut max_rel_shift = 0.0f32;
        for i in 0..dim {
            let gi = grad[i] * inv_p;
            adam_m[i] = b1 * adam_m[i] + (1.0 - b1) * gi;
            adam_v[i] = b2 * adam_v[i] + (1.0 - b2) * gi * gi;
            let m_hat = adam_m[i] / (1.0 - b1.powf(t_f));
            let v_hat = adam_v[i] / (1.0 - b2.powf(t_f));
            let step = lr * m_hat / (v_hat.sqrt() + 1e-8);
            theta[i] += (step as f32) * scales[i];
            let rel = (theta[i] - theta0[i]).abs() / scales[i];
            if rel > max_rel_shift {
                max_rel_shift = rel;
            }
        }

        println!(
            "Gen {:2}/{gens} | train_loss_avg={:.2} | rms_diff={:.2} | max_rel_shift={:.2}x | wall={:.1}s",
            g,
            0.5 * (sum_pos + sum_neg) / pop_pairs as f64,
            rms,
            max_rel_shift,
            tg.elapsed().as_secs_f64()
        );

        if g % 2 == 0 || g == gens {
            let tv = Instant::now();
            let cand_mdl = apply_theta(&base_mdl, &theta, n_w3);
            let val_res = eval_seeds_parallel(&cand_mdl, &dev20, 400, step_cost_cp, risk_beta);
            let val_loss = summarize_val(
                &format!("Gen {g:2} CAND dev20@s400"),
                &val_res,
                tail_mode,
                tv.elapsed().as_secs_f64(),
            );
            if val_loss < best_val_loss {
                best_val_loss = val_loss;
                best_theta = theta.clone();
                let mut best_mdl = apply_theta(&base_mdl, &best_theta, n_w3);
                best_mdl.prepare_fast();
                best_mdl.save_to_file(&out_path).expect("save best model");
                println!("  >>> NEW BEST saved to {out_path} (dev20 loss={best_val_loss:.2})!");
            }
        }
    }

    // Print top parameter shifts of best_theta vs theta0
    let mut shifts: Vec<(usize, f32, f32, f32)> = (0..STRATEGIC_DENSE.len())
        .map(|k| (STRATEGIC_DENSE[k], theta0[k], best_theta[k], (best_theta[k] - theta0[k]) / scales[k]))
        .collect();
    shifts.sort_by(|a, b| b.3.abs().partial_cmp(&a.3.abs()).unwrap());
    println!("\nTop 10 Dense Weight Shifts (best vs BC-4):");
    for (idx, old, new, rel) in shifts.iter().take(10) {
        println!("  dense[{idx:2}]: {old:+.3} -> {new:+.3} ({rel:+.2}x scale)");
    }
}
