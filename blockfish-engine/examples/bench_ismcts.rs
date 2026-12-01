//! Legal `p=5` benchmark for Zero-Strategy-Fusion SO-ISMCTS (`ismcts.rs`)
//! reporting true batch Wall Time, games/hour, states/hour, average expansion depth,
//! post-spawn effective depth, topout%, and paired delta ± SE / 95% CI.

use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
        BagTracker, BeamConfig, ExpectiBeamConfig, ExpectiBeamSearcher, FastAI, GameContext,
        IsMctsConfig, IsMctsSearcher, SpatialValueModel,
    },
    Input, StackerExt as _,
};
use std::sync::Arc;
use std::time::Instant;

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

fn h1_blocks_over(stacker: &Stacker) -> usize {
    let g = garbage_rows(stacker);
    if g == 0 {
        return 0;
    }
    let mut row_top = [false; 10];
    for ((r, c), _) in stacker.matrix() {
        if r == g - 1 {
            row_top[c as usize] = true;
        }
    }
    if let Some(c1) = (0..10u16).find(|&c| !row_top[c as usize]) {
        let mut bo = 0usize;
        for ((r, c), _) in stacker.matrix() {
            if r >= g && c == c1 {
                bo += 1;
            }
        }
        bo
    } else {
        0
    }
}

#[derive(Clone, Debug, Default)]
struct GameRes {
    seed: u64,
    pieces: usize,
    topout: bool,
    nds: usize,
    cov_nxt: usize,
    ds_total: usize,
    avg_evals: f64,
    avg_depth: f64,
    post_spawn_depth: f64,
    eg_moves: usize,
    avg_trans_hits: f64,
    elapsed_s: f64,
}

fn play_beam_seed(seed: u64, cfg: &BeamConfig) -> GameRes {
    let t0 = Instant::now();
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut ai = FastAI::new(cfg.clone());

    let mut res = GameRes {
        seed,
        ..Default::default()
    };
    let mut eval_sum = 0usize;

    while res.ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = stacker.snapshot().unwrap();
        assert!(snap.queue.len() <= 6, "illegal preview length");
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(res.ds_total) as u16;
        let mv = match ai.best_move(&snap, Some(g_rows), Some(rem_g)) {
            Some(r) => r,
            None => break,
        };
        eval_sum += mv.nodes_evaluated;
        let mut inputs = mv.inputs;
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        res.pieces += 1;
        res.ds_total += ds;
        res.nds += lines.saturating_sub(ds);
        if ds > 0 && h1_blocks_over(&stacker) > 0 {
            res.cov_nxt += 1;
        }
        if res.pieces >= 400 {
            break;
        }
    }
    res.topout = res.ds_total < 100;
    res.avg_evals = eval_sum as f64 / res.pieces.max(1) as f64;
    res.elapsed_s = t0.elapsed().as_secs_f64();
    res
}

fn play_ismcts_seed(seed: u64, cfg: &IsMctsConfig) -> GameRes {
    let t0 = Instant::now();
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = IsMctsSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();

    let mut res = GameRes {
        seed,
        ..Default::default()
    };
    let mut eval_sum = 0usize;
    let mut depth_sum = 0.0f64;
    let mut depth_cnt = 0usize;
    let mut ps_depth_sum = 0.0f64;
    let mut ps_depth_cnt = 0usize;
    let mut trans_sum = 0usize;

    while res.ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = stacker.snapshot().unwrap();
        assert!(snap.queue.len() <= 6, "illegal preview length");
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(res.ds_total) as u16;
        let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
        let ctx = GameContext {
            garbage_rows: Some(g_rows),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(bag_mask),
        };
        let r = searcher.search_with_ctx(&snap, ctx, cfg);
        if r.inputs.is_empty() {
            break;
        }
        eval_sum += r.mlp_evals;
        if r.used_endgame_solver {
            res.eg_moves += 1;
        } else {
            depth_sum += r.avg_sim_depth;
            depth_cnt += 1;
            if r.spawn_sims > 0 {
                ps_depth_sum += r.post_spawn_avg_depth;
                ps_depth_cnt += 1;
            }
            trans_sum += r.trans_hits;
        }

        let mut inputs = r.inputs;
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        res.pieces += 1;
        res.ds_total += ds;
        res.nds += lines.saturating_sub(ds);
        if ds > 0 && h1_blocks_over(&stacker) > 0 {
            res.cov_nxt += 1;
        }
        if res.pieces >= 400 {
            break;
        }
    }
    res.topout = res.ds_total < 100;
    res.avg_evals = eval_sum as f64 / res.pieces.max(1) as f64;
    res.avg_depth = if depth_cnt > 0 {
        depth_sum / depth_cnt as f64
    } else {
        0.0
    };
    res.post_spawn_depth = if ps_depth_cnt > 0 {
        ps_depth_sum / ps_depth_cnt as f64
    } else {
        0.0
    };
    res.avg_trans_hits = if depth_cnt > 0 {
        trans_sum as f64 / depth_cnt as f64
    } else {
        0.0
    };
    res.elapsed_s = t0.elapsed().as_secs_f64();
    res
}

fn play_expecti_seed(seed: u64, cfg: &ExpectiBeamConfig) -> GameRes {
    let t0 = Instant::now();
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = ExpectiBeamSearcher::new_srs();
    let mut bag_tracker = BagTracker::new();

    let mut res = GameRes {
        seed,
        ..Default::default()
    };
    let mut eval_sum = 0usize;
    let mut depth_sum = 0.0f64;
    let mut depth_cnt = 0usize;

    while res.ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = stacker.snapshot().unwrap();
        assert!(snap.queue.len() <= 6, "illegal preview length");
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(res.ds_total) as u16;
        let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
        let ctx = GameContext {
            garbage_rows: Some(g_rows),
            remaining_garbage: Some(rem_g),
            next_bag_mask: Some(bag_mask),
        };
        let r = searcher.search_with_ctx(&snap, ctx, cfg);
        if r.inputs.is_empty() {
            break;
        }
        eval_sum += r.mlp_evals;
        if r.used_endgame_solver {
            res.eg_moves += 1;
        } else {
            depth_sum += r.avg_boundary_depth;
            depth_cnt += 1;
        }

        let mut inputs = r.inputs;
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        res.pieces += 1;
        res.ds_total += ds;
        res.nds += lines.saturating_sub(ds);
        if ds > 0 && h1_blocks_over(&stacker) > 0 {
            res.cov_nxt += 1;
        }
        if res.pieces >= 400 {
            break;
        }
    }
    res.topout = res.ds_total < 100;
    res.avg_evals = eval_sum as f64 / res.pieces.max(1) as f64;
    res.avg_depth = if depth_cnt > 0 {
        depth_sum / depth_cnt as f64
    } else {
        0.0
    };
    res.elapsed_s = t0.elapsed().as_secs_f64();
    res
}

fn run_parallel<T, F>(seeds: &[u64], f: F) -> (Vec<T>, f64)
where
    T: Send,
    F: Fn(u64) -> T + Sync,
{
    let batch_t0 = Instant::now();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(seeds.len().max(1));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..seeds.len()).map(|_| None).collect();
    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= seeds.len() {
                        break;
                    }
                    local.push((i, f(seeds[i])));
                }
                local
            }));
        }
        for h in handles {
            for (i, r) in h.join().unwrap() {
                out[i] = Some(r);
            }
        }
    });
    let wall_s = batch_t0.elapsed().as_secs_f64();
    (out.into_iter().map(|x| x.unwrap()).collect(), wall_s)
}

fn summarize(label: &str, res: &[GameRes], wall_s: f64, ref_res: Option<&[GameRes]>) {
    let n_all = res.len();
    let ok: Vec<&GameRes> = res.iter().filter(|r| !r.topout).collect();
    let top = n_all - ok.len();
    let top_pct = 100.0 * top as f64 / n_all.max(1) as f64;
    let mean = if ok.is_empty() {
        f64::NAN
    } else {
        ok.iter().map(|r| r.pieces as f64).sum::<f64>() / ok.len() as f64
    };
    let min_p = ok.iter().map(|r| r.pieces).min().unwrap_or(0);
    let max_p = ok.iter().map(|r| r.pieces).max().unwrap_or(0);
    let nds = if ok.is_empty() {
        0.0
    } else {
        ok.iter().map(|r| r.nds as f64).sum::<f64>() / ok.len() as f64
    };
    let cov = if ok.is_empty() {
        0.0
    } else {
        ok.iter().map(|r| r.cov_nxt as f64).sum::<f64>() / ok.len() as f64
    };
    let total_states: usize = res.iter().map(|r| r.pieces).sum();
    let games_hr = (n_all as f64) * 3600.0 / wall_s.max(1e-6);
    let states_hr = (total_states as f64) * 3600.0 / wall_s.max(1e-6);
    let avg_d = res.iter().map(|r| r.avg_depth).sum::<f64>() / n_all.max(1) as f64;
    let ps_d = res.iter().map(|r| r.post_spawn_depth).sum::<f64>() / n_all.max(1) as f64;
    let eg_mv = res.iter().map(|r| r.eg_moves as f64).sum::<f64>() / n_all.max(1) as f64;
    let tr_hit = res.iter().map(|r| r.avg_trans_hits).sum::<f64>() / n_all.max(1) as f64;

    let delta_str = if let Some(rr) = ref_res {
        let mut diffs = Vec::new();
        let mut w = 0usize;
        let mut t = 0usize;
        let mut l = 0usize;
        for (a, b) in res.iter().zip(rr.iter()) {
            if !a.topout && !b.topout {
                let d = a.pieces as f64 - b.pieces as f64;
                diffs.push(d);
                if a.pieces < b.pieces {
                    w += 1;
                } else if a.pieces == b.pieces {
                    t += 1;
                } else {
                    l += 1;
                }
            }
        }
        if diffs.is_empty() {
            String::new()
        } else {
            let n = diffs.len() as f64;
            let md = diffs.iter().sum::<f64>() / n;
            let var = if diffs.len() > 1 {
                diffs.iter().map(|&x| (x - md) * (x - md)).sum::<f64>() / (n - 1.0)
            } else {
                0.0
            };
            let se = (var / n).sqrt();
            format!(
                " | vs_ref={:+.2}±{:.2} 95%CI=[{:+.2},{:+.2}] W/T/L={}/{}/{}",
                md,
                se,
                md - 1.96 * se,
                md + 1.96 * se,
                w,
                t,
                l
            )
        }
    } else {
        String::new()
    };

    println!(
        "{:<24} n={:2}/{:2} top={:4.1}% mean={:6.2} [{:3}..{:3}] nds={:5.2} cov={:4.1}% | wall={:5.1}s g/hr={:6.1} st/hr={:8.0} | avg_d={:4.2} ps_d={:4.2} eg={:4.1} tr={:5.1}{}",
        label,
        ok.len(),
        n_all,
        top_pct,
        mean,
        min_p,
        max_p,
        nds,
        cov,
        wall_s,
        games_hr,
        states_hr,
        avg_d,
        ps_d,
        eg_mv,
        tr_hit,
        delta_str
    );
    let per_seed: Vec<String> = res
        .iter()
        .map(|r| {
            if r.topout {
                format!("{}:TOP", r.seed)
            } else {
                format!("{}:{}", r.seed, r.pieces)
            }
        })
        .collect();
    println!("  seeds: [{}]", per_seed.join(", "));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("ablate");
    let model_path = args
        .get(2)
        .map(|s| s.as_str())
        .unwrap_or("models/spatial_bc4.txt");
    let n_seeds: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let seed_start: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20001);
    let seeds: Vec<u64> = (seed_start..seed_start + n_seeds as u64).collect();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);

    let sm = Arc::new(SpatialValueModel::load_from_file(model_path).expect("load spatial_bc4"));
    println!(
        "=== SO-ISMCTS Legal p=5 Benchmark [mode={}] ===\nModel: {} | Seeds: {}..={} (n={}) | CPU threads: {}\n",
        mode,
        model_path,
        seed_start,
        seed_start + n_seeds as u64 - 1,
        n_seeds,
        workers
    );

    let base_m = IsMctsConfig {
        simulations: 2400,
        max_depth: 12,
        max_actions: 10,
        root_max_actions: 16,
        c_puct: 1.5,
        prior_temp: 120.0,
        fpu_penalty: 80.0,
        q_scale: 250.0,
        select_by_visits: false,
        backup_mode: 1,
        step_cost_cp: 100.0,
        split_tail_preview: false,
        use_endgame_solver: false,
        use_transposition: false,
        spatial_model: Some(sm.clone()),
        ..Default::default()
    };

    if mode == "dual_prior" {
        let prior_path = args
            .get(5)
            .map(|s| s.as_str())
            .unwrap_or("models/spatial_m5005_elite.txt");
        let sims: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2400);
        let mut psm_raw = SpatialValueModel::load_from_file(prior_path).expect("load policy_prior");
        psm_raw.prepare_fast();
        let psm = Arc::new(psm_raw);
        let mut vsm_raw = SpatialValueModel::load_from_file(model_path).expect("load spatial_model");
        vsm_raw.prepare_fast();
        let vsm = Arc::new(vsm_raw);

        let mut cfg_base = base_m.clone();
        cfg_base.simulations = sims;
        cfg_base.max_depth = 12;
        cfg_base.backup_mode = 1;
        cfg_base.split_tail_preview = false;
        cfg_base.use_endgame_solver = true;
        cfg_base.use_transposition = true;
        cfg_base.dag_propagate_parents = true;
        cfg_base.cpw_alpha = 0.0;
        cfg_base.cpw_tail_alpha = 0.0;
        cfg_base.spatial_model = Some(vsm.clone());
        cfg_base.policy_prior = None;
        let (res_base, w_base) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg_base));
        summarize(&format!("Base_V=M1_P=M1_s{}", sims), &res_base, w_base, None);

        let mut cfg_dual = cfg_base.clone();
        cfg_dual.policy_prior = Some(psm.clone());
        let (res_dual, w_dual) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg_dual));
        summarize(&format!("Dual_V=M1_P=M2_s{}", sims), &res_dual, w_dual, Some(&res_base));

        let mut cfg_swap = cfg_base.clone();
        cfg_swap.spatial_model = Some(psm.clone());
        cfg_swap.policy_prior = Some(vsm.clone());
        let (res_swap, w_swap) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg_swap));
        summarize(&format!("Swap_V=M2_P=M1_s{}", sims), &res_swap, w_swap, Some(&res_base));
        return;
    }

    if mode == "single_s2400" {
        let sims: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2400);
        let mut cfg = base_m.clone();
        cfg.simulations = sims;
        cfg.max_depth = if sims >= 12000 { 16 } else { 12 };
        cfg.backup_mode = 1;
        cfg.split_tail_preview = false;
        cfg.use_endgame_solver = true;
        cfg.use_transposition = true;
        cfg.dag_propagate_parents = true;
        cfg.cpw_alpha = 0.0;
        cfg.cpw_tail_alpha = 0.0;
        let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
        summarize(&format!("SO_ISMCTS_s{}", sims), &res, wall_s, None);
        return;
    }

    if mode == "wide_act" {
        let sims: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2400);
        let mut cfg0 = base_m.clone();
        cfg0.simulations = sims;
        cfg0.max_depth = 12;
        cfg0.backup_mode = 1;
        cfg0.split_tail_preview = false;
        cfg0.use_endgame_solver = true;
        cfg0.use_transposition = true;
        cfg0.dag_propagate_parents = true;
        cfg0.cpw_alpha = 0.0;
        cfg0.cpw_tail_alpha = 0.0;
        let (r0, w0) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg0));
        summarize(&format!("Base_a10_r16_fpu80_s{}", sims), &r0, w0, None);

        let mut cfg1 = cfg0.clone();
        cfg1.max_actions = 18;
        cfg1.root_max_actions = 24;
        cfg1.fpu_penalty = 40.0;
        cfg1.prior_temp = 150.0;
        let (r1, w1) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg1));
        summarize(&format!("Wide_a18_r24_fpu40_s{}", sims), &r1, w1, Some(&r0));

        let mut cfg2 = cfg0.clone();
        cfg2.max_actions = 14;
        cfg2.root_max_actions = 24;
        cfg2.fpu_penalty = 20.0;
        cfg2.c_puct = 2.0;
        cfg2.prior_temp = 160.0;
        let (r2, w2) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg2));
        summarize(&format!("Exp_a14_r24_fpu20_c2_s{}", sims), &r2, w2, Some(&r0));
        return;
    }

    if mode == "sharp_deep" {
        let sims: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1200);
        let mut cfg0 = base_m.clone();
        cfg0.simulations = sims;
        cfg0.max_depth = 14;
        cfg0.backup_mode = 1;
        cfg0.split_tail_preview = false;
        cfg0.use_endgame_solver = true;
        cfg0.use_transposition = true;
        cfg0.dag_propagate_parents = true;
        cfg0.cpw_alpha = 0.0;
        cfg0.cpw_tail_alpha = 0.0;
        let (r0, w0) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg0));
        summarize(&format!("Base_a10_c15_t120_s{}", sims), &r0, w0, None);

        let mut cfg1 = cfg0.clone();
        cfg1.max_actions = 6;
        cfg1.root_max_actions = 14;
        cfg1.c_puct = 1.0;
        cfg1.prior_temp = 90.0;
        cfg1.fpu_penalty = 110.0;
        let (r1, w1) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg1));
        summarize(&format!("Sharp_a6_c10_t90_s{}", sims), &r1, w1, Some(&r0));

        let mut cfg2 = cfg0.clone();
        cfg2.max_actions = 5;
        cfg2.root_max_actions = 12;
        cfg2.c_puct = 0.8;
        cfg2.prior_temp = 80.0;
        cfg2.fpu_penalty = 130.0;
        let (r2, w2) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg2));
        summarize(&format!("Ultra_a5_c08_t80_s{}", sims), &r2, w2, Some(&r0));
        return;
    }

    if mode == "nocpw_scale_b1" || mode == "nocpw_scale_b4" {
        let bm: u8 = if mode == "nocpw_scale_b1" { 1 } else { 4 };
        let tag = if bm == 1 { "B1_BellMin" } else { "B4_VisitW" };
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &sims in &[1200usize, 2400, 4800] {
            let name = format!("TruncTailApprox_noCPW_{}_s{}", tag, sims);
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.backup_mode = bm;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_alpha = 0.0;
            cfg.cpw_tail_alpha = 0.0;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(&name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "g9_fixes20" {
        for &(name, sims, topk, worlds, rmode) in &[
            ("Fix1_G9RiskGuard_NonNeg_s2200", 2200usize, 4usize, 16usize, 1u8),
            ("Fix2_G9ClearOrder_TieBreak_s2400", 2400, 4, 1, 2),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.backup_mode = 1;
            cfg.steady_g4 = true;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_alpha = 0.0;
            cfg.g9_rerank_topk = topk;
            cfg.g9_rerank_worlds = worlds;
            cfg.g9_rerank_sims = 0;
            cfg.g9_rerank_mode = rmode;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, None);
        }
        return;
    }

    if mode == "g4_ctrl20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sims) in &[
            ("G4ApproxPlanning_s1600", 1600usize),
            ("G4ApproxPlanning_s2200", 2200),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.backup_mode = 1;
            cfg.steady_g4 = true;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_alpha = 0.0;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "g9_flip_audit" {
        println!("=== G9 First-Order Diff Root-Flip Decision Audit (seeds {}..={}) ===", seeds[0], seeds[seeds.len() - 1]);
        let mut cfg_g4 = base_m.clone();
        cfg_g4.simulations = 2200;
        cfg_g4.max_depth = 16;
        cfg_g4.backup_mode = 1;
        cfg_g4.steady_g4 = true;
        cfg_g4.split_tail_preview = false;
        cfg_g4.use_endgame_solver = true;
        cfg_g4.use_transposition = true;
        cfg_g4.dag_propagate_parents = true;
        cfg_g4.cpw_alpha = 0.0;

        let mut cfg_hyb = cfg_g4.clone();
        cfg_hyb.g9_rerank_topk = 4;
        cfg_hyb.g9_rerank_worlds = 16;
        cfg_hyb.g9_rerank_sims = 0;

        let mut cfg_cont = cfg_g4.clone();
        cfg_cont.simulations = 600;

        let mut searcher = IsMctsSearcher::new_srs();
        let mut total_moves = 0usize;
        let mut flips = 0usize;
        let mut flip_clr_to_noclr = 0usize;
        let mut flip_noclr_to_clr = 0usize;
        let mut flip_noclr_to_noclr = 0usize;
        let mut flip_clr_to_clr = 0usize;
        let mut rank_counts = [0usize; 5]; // rank 1..4
        let mut dq_g4_sum = 0.0f64;
        let mut d_g9_orig_sum = 0.0f64;
        let mut d_g9_new_sum = 0.0f64;
        let mut sp_orig_sum = 0usize;
        let mut sp_new_sum = 0usize;
        let mut cont_diffs: Vec<f64> = Vec::new();

        let play_out = |mut st: Stacker, mut bt: BagTracker, mut ds_t: usize, cfg_p: &IsMctsConfig, srch: &mut IsMctsSearcher| -> usize {
            let mut p = 0usize;
            while ds_t < 100 && st.current_piece_type().is_some() && p < 300 {
                let sn = st.snapshot().unwrap();
                let g = garbage_rows(&st);
                let rem = 100usize.saturating_sub(ds_t) as u16;
                let bm = bt.observe(sn.hold, &sn.queue[..sn.queue.len().min(6)]);
                let cx = GameContext { garbage_rows: Some(g), remaining_garbage: Some(rem), next_bag_mask: Some(bm) };
                let r = srch.search_with_ctx(&sn, cx, cfg_p);
                if r.inputs.is_empty() { break; }
                let mut ins = r.inputs;
                ins.pop();
                st.run(ins);
                let (_l, ds) = st.hard_drop();
                ds_t += ds;
                p += 1;
            }
            if ds_t < 100 { 400 } else { p }
        };

        for &sd in &seeds {
            let mut game_cfg = BSConfig::default();
            game_cfg.garbage.total_lines = Some(100);
            game_cfg.prng_seed = Some(sd);
            let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
            let mut bt = BagTracker::new();
            let mut ds_tot = 0usize;
            let mut ply = 0usize;

            while ds_tot < 100 && stacker.current_piece_type().is_some() && ply < 350 {
                let snap = stacker.snapshot().unwrap();
                let g = garbage_rows(&stacker);
                let rem = 100usize.saturating_sub(ds_tot) as u16;
                let bm = bt.observe(snap.hold, &snap.queue[..snap.queue.len().min(6)]);
                let ctx = GameContext { garbage_rows: Some(g), remaining_garbage: Some(rem), next_bag_mask: Some(bm) };

                let r_g4 = searcher.search_with_ctx(&snap, ctx, &cfg_g4);
                if r_g4.inputs.is_empty() { break; }
                total_moves += 1;

                if !r_g4.used_endgame_solver && r_g4.root_candidates.len() > 1 {
                    let r_hyb = searcher.search_with_ctx(&snap, ctx, &cfg_hyb);
                    if r_hyb.inputs != r_g4.inputs {
                        flips += 1;
                        // Sort G4 candidates by Q_G4 ascending (among visits >= max_v/8)
                        let max_v = r_g4.root_candidates.iter().map(|x| x.1).max().unwrap_or(0);
                        let min_v = (max_v / 8).max(1);
                        let mut by_q = r_g4.root_candidates.clone();
                        by_q.sort_by(|a, b| {
                            (b.1 >= min_v).cmp(&(a.1 >= min_v)).then_with(|| a.2.total_cmp(&b.2))
                        });
                        let q_g4_orig = r_g4.best_q as f64;
                        let q_hyb_new = r_hyb.best_q as f64;
                        // Measure actual 1-step lines & n_spawn_g9 on orig vs new via cloned Stacker!
                        let mut st_o = stacker.clone();
                        let mut ins_o = r_g4.inputs.clone();
                        ins_o.pop();
                        st_o.run(ins_o);
                        let (l_o, ds_o) = st_o.hard_drop();
                        let g_o_after = garbage_rows(&st_o);
                        let nsp_o = (g_o_after as usize).saturating_sub((g as usize).saturating_sub(ds_o));

                        let mut st_n = stacker.clone();
                        let mut ins_n = r_hyb.inputs.clone();
                        ins_n.pop();
                        st_n.run(ins_n);
                        let (l_n, ds_n) = st_n.hard_drop();
                        let g_n_after = garbage_rows(&st_n);
                        let nsp_n = (g_n_after as usize).saturating_sub((g as usize).saturating_sub(ds_n));

                        if l_o > 0 && l_n == 0 { flip_clr_to_noclr += 1; }
                        else if l_o == 0 && l_n > 0 { flip_noclr_to_clr += 1; }
                        else if l_o == 0 && l_n == 0 { flip_noclr_to_noclr += 1; }
                        else { flip_clr_to_clr += 1; }

                        sp_orig_sum += nsp_o;
                        sp_new_sum += nsp_n;

                        // Exact FastPlace match for both orig and new in G4's ranked candidates
                        let fp_eq = |a: blockfish::ai::fast::FastPlace, b: blockfish::ai::fast::FastPlace| -> bool {
                            a.did_hold == b.did_hold
                                && a.color_idx == b.color_idx
                                && a.tf == b.tf
                                && a.norm_i == b.norm_i
                                && a.norm_j == b.norm_j
                        };
                        let fp_orig = r_g4.best_place.expect("orig best_place");
                        let fp_new = r_hyb.best_place.expect("new best_place");
                        let pos_new = by_q
                            .iter()
                            .position(|c| fp_eq(c.0, fp_new))
                            .expect("new best_place must exist in G4 root_candidates");
                        let pos_orig = by_q
                            .iter()
                            .position(|c| fp_eq(c.0, fp_orig))
                            .expect("orig best_place must exist in G4 root_candidates");
                        let new_rank = (pos_new + 1).min(4);
                        let q_g4_orig_exact = by_q[pos_orig].2;
                        let q_g4_new = by_q[pos_new].2;
                        rank_counts[new_rank] += 1;
                        let dq_g4 = q_g4_new - q_g4_orig_exact;
                        let delta_new = q_hyb_new - q_g4_new;
                        dq_g4_sum += dq_g4;
                        d_g9_new_sum += delta_new;
                        d_g9_orig_sum += 0.0;

                        let mut cont_str = String::new();
                        if cont_diffs.len() < 25 {
                            let p_o = play_out(st_o, bt.clone(), ds_tot + ds_o, &cfg_cont, &mut searcher);
                            let p_n = play_out(st_n, bt.clone(), ds_tot + ds_n, &cfg_cont, &mut searcher);
                            let diff = (p_n as f64) - (p_o as f64);
                            cont_diffs.push(diff);
                            cont_str = format!(" | cont_diff={:+.0} (orig={} new={})", diff, p_o, p_n);
                        }
                        if flips <= 15 {
                            println!(
                                "  flip#{:2} sd={} ply={:3} g={}: orig(l={},sp={},Q4={:.0}) -> new(rank=#{},l={},sp={},Q4={:.0},Qhyb={:.0},dQ4={:+.0},dG9_new={:+.0}){}",
                                flips, sd, ply, g, l_o, nsp_o, q_g4_orig, new_rank, l_n, nsp_n, q_g4_new, q_hyb_new, dq_g4, delta_new, cont_str
                            );
                        }
                    }
                }

                let mut ins = r_g4.inputs;
                ins.pop();
                stacker.run(ins);
                let (_l, ds) = stacker.hard_drop();
                ds_tot += ds;
                ply += 1;
            }
        }
        let fl = flips.max(1) as f64;
        println!(
            "\nSummary: moves={} | flips={} ({:.1}%) | clear->noclear={} ({:.1}%), noclear->clear={} ({:.1}%), noclear->noclear={} ({:.1}%), clear->clear={}",
            total_moves, flips, 100.0 * flips as f64 / total_moves.max(1) as f64,
            flip_clr_to_noclr, 100.0 * flip_clr_to_noclr as f64 / fl,
            flip_noclr_to_clr, 100.0 * flip_noclr_to_clr as f64 / fl,
            flip_noclr_to_noclr, 100.0 * flip_noclr_to_noclr as f64 / fl,
            flip_clr_to_clr
        );
        println!(
            "  Flip stats: mean dQ_G4={:+.1} cp | mean dG9_new={:+.1} cp | mean n_spawn: orig={:.2} -> new={:.2} | new_rank dist: #1={}, #2={}, #3={}, #4={}",
            dq_g4_sum / fl, d_g9_new_sum / fl, sp_orig_sum as f64 / fl, sp_new_sum as f64 / fl,
            rank_counts[1], rank_counts[2], rank_counts[3], rank_counts[4]
        );
        let _ = d_g9_orig_sum;
        if !cont_diffs.is_empty() {
            let n_c = cont_diffs.len();
            let m_c = cont_diffs.iter().sum::<f64>() / n_c as f64;
            let sd_c = if n_c > 1 {
                (cont_diffs.iter().map(|x| (x - m_c).powi(2)).sum::<f64>() / (n_c as f64 - 1.0)).sqrt()
            } else { 0.0 };
            let se_c = sd_c / (n_c as f64).sqrt();
            let w_c = cont_diffs.iter().filter(|&&x| x < 0.0).count();
            let t_c = cont_diffs.iter().filter(|&&x| x == 0.0).count();
            let l_c = cont_diffs.iter().filter(|&&x| x > 0.0).count();
            println!(
                "  Paired continuation outcome (n={} flips): mean(new - orig) = {:+.2} ± {:.2} pcs | W/T/L = {}/{}/{}",
                n_c, m_c, se_c, w_c, t_c, l_c
            );
        }
        return;
    }

    if mode == "g9_hybrid20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sims, topk, worlds, msims) in &[
            ("G4ApproxPlanning_s2400", 2400usize, 0usize, 0usize, 0usize),
            ("G4Prop_s1600_Step1G9_G4Mini16", 1600, 4, 12, 16),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.backup_mode = 1;
            cfg.steady_g4 = true;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_alpha = 0.0;
            cfg.g9_rerank_topk = topk;
            cfg.g9_rerank_worlds = worlds;
            cfg.g9_rerank_sims = msims;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "g9_hybrid20_m0" {
        for &(name, sims, topk, worlds, msims) in &[
            ("G4Prop_s2200_1stOrderG9Diff", 2200usize, 4usize, 16usize, 0usize),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.backup_mode = 1;
            cfg.steady_g4 = true;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_alpha = 0.0;
            cfg.g9_rerank_topk = topk;
            cfg.g9_rerank_worlds = worlds;
            cfg.g9_rerank_sims = msims;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, None);
        }
        return;
    }

    if mode == "steady_ab20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sg4) in &[
            ("TruncTailApprox_noCPW_steadyG4_true", true),
            ("TruncTailApprox_noCPW_exactJstrisG9", false),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = 2400;
            cfg.max_depth = 16;
            cfg.backup_mode = 1;
            cfg.steady_g4 = sg4;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_alpha = 0.0;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "td_causal_audit" {
        let extract_vis = |snap: &blockfish::ai::Snapshot| -> (Option<u8>, [u8; 6], usize) {
            let q_len = snap.queue.len().min(6);
            let mut vis = [0u8; 6];
            for i in 0..q_len {
                vis[i] = color_to_idx(snap.queue[i]) as u8;
            }
            let hold = snap.hold.map(|c| color_to_idx(c) as u8);
            (hold, vis, q_len)
        };

        #[derive(Clone, Default)]
        struct StepRec {
            d_place: f64,
            d_spawn: f64,
            d_queue: f64,
            delta: f64,
            n_spawn: usize,
            lines: usize,
            ds: usize,
            rem_g: u16,
            rows: u8,
        }
        #[derive(Clone, Default)]
        struct GameTraj {
            steps: Vec<StepRec>,
            k_drifts: [Vec<f64>; 4], // k=1,2,4,8
            cal_errs: Vec<f64>,
            audit_states: Vec<(blockfish::ai::Snapshot, GameContext)>,
        }

        let mut roll_cfg = base_m.clone();
        roll_cfg.simulations = 1200;
        roll_cfg.max_depth = 16;
        roll_cfg.backup_mode = 1;
        roll_cfg.split_tail_preview = false;
        roll_cfg.use_endgame_solver = true;
        roll_cfg.use_transposition = true;
        roll_cfg.dag_propagate_parents = true;
        roll_cfg.cpw_alpha = 0.0;

        let sm_c = sm.clone();
        let seed0 = seeds[0];
        let (trajs, wall_s) = run_parallel(&seeds, |sd| {
            let mut game_cfg = BSConfig::default();
            game_cfg.garbage.total_lines = Some(100);
            game_cfg.prng_seed = Some(sd);
            let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
            let mut searcher = IsMctsSearcher::new_srs();
            let mut bt = BagTracker::new();
            let mut ds_tot = 0usize;
            let mut ply = 0usize;
            let mut gt = GameTraj::default();
            let mut v_seq: Vec<f64> = Vec::new();

            while ds_tot < 100 && stacker.current_piece_type().is_some() && ply < 350 {
                let snap0 = stacker.snapshot().unwrap();
                let g0 = garbage_rows(&stacker);
                let rem0 = 100usize.saturating_sub(ds_tot) as u16;
                let bm0 = bt.observe(snap0.hold, &snap0.queue[..snap0.queue.len().min(6)]);
                let fb0 = FastBoard::from_basic_matrix(&snap0.matrix, g0);
                let (h0, vis0, vl0) = extract_vis(&snap0);
                let v0 = IsMctsSearcher::eval_board_v_bc4(&sm_c, &fb0, rem0, h0, &vis0[..vl0], bm0);
                let ctx0 = GameContext {
                    garbage_rows: Some(g0),
                    remaining_garbage: Some(rem0),
                    next_bag_mask: Some(bm0),
                };
                if sd <= seed0 + 2 && ply % 10 == 5 && rem0 > 12 {
                    gt.audit_states.push((snap0.clone(), ctx0));
                }
                let r = searcher.search_with_ctx(&snap0, ctx0, &roll_cfg);
                if r.inputs.is_empty() { break; }
                let mut ins = r.inputs;
                ins.pop();
                stacker.run(ins);
                let (lines, ds) = stacker.hard_drop();
                ds_tot += ds;
                v_seq.push(v0);

                if ds_tot < 100 && stacker.current_piece_type().is_some() {
                    let snap1 = stacker.snapshot().unwrap();
                    let g1 = garbage_rows(&stacker);
                    let rem1 = 100usize.saturating_sub(ds_tot) as u16;
                    let bm1 = {
                        let mut bt_peek = bt.clone();
                        bt_peek.observe(snap1.hold, &snap1.queue[..snap1.queue.len().min(6)])
                    };
                    let fb_after = FastBoard::from_basic_matrix(&snap1.matrix, g1);
                    let g_no_spawn = (g0 as usize).saturating_sub(ds);
                    let n_spawn = (g1 as usize).saturating_sub(g_no_spawn);
                    // Reconstruct exact intermediate board B_placed (after placement/clear, BEFORE spawn)
                    let mut fb_placed = fb_after;
                    if n_spawn > 0 && (fb_after.rows as usize) >= n_spawn {
                        let new_r = (fb_after.rows as usize) - n_spawn;
                        for rr in 0..new_r {
                            fb_placed.data[rr] = fb_after.data[rr + n_spawn];
                        }
                        for rr in new_r..(fb_after.rows as usize) {
                            fb_placed.data[rr] = 0;
                        }
                        fb_placed.rows = new_r as u8;
                        fb_placed.garbage_rows = fb_after.garbage_rows.saturating_sub(n_spawn as u8);
                    }
                    let (h1, vis1, vl1) = extract_vis(&snap1);
                    let v1 = IsMctsSearcher::eval_board_v_bc4(&sm_c, &fb_placed, rem1, h0, &vis0[..vl0], bm0);
                    let v2 = IsMctsSearcher::eval_board_v_bc4(&sm_c, &fb_after, rem1, h0, &vis0[..vl0], bm0);
                    let v3 = IsMctsSearcher::eval_board_v_bc4(&sm_c, &fb_after, rem1, h1, &vis1[..vl1], bm1);
                    let d_place = (100.0 + v1) - v0;
                    let d_spawn = v2 - v1;
                    let d_queue = v3 - v2;
                    let delta = (100.0 + v3) - v0;
                    assert!((d_place + d_spawn + d_queue - delta).abs() < 1e-6);
                    gt.steps.push(StepRec {
                        d_place,
                        d_spawn,
                        d_queue,
                        delta,
                        n_spawn,
                        lines,
                        ds,
                        rem_g: rem0,
                        rows: fb0.rows,
                    });
                }
                ply += 1;
            }
            if ds_tot >= 100 && v_seq.len() >= 10 {
                let t_tot = v_seq.len();
                for t in 0..t_tot {
                    gt.cal_errs.push(v_seq[t] - 100.0 * ((t_tot - t) as f64));
                }
                for (ki, &k) in [1usize, 2, 4, 8].iter().enumerate() {
                    for t in 0..t_tot.saturating_sub(k) {
                        gt.k_drifts[ki].push(((100.0 * k as f64 + v_seq[t + k]) - v_seq[t]) / (k as f64));
                    }
                }
            }
            gt
        });

        let cluster_stats = |per_game_vals: &[Vec<f64>]| -> (usize, usize, f64, f64) {
            let mut g_means = Vec::new();
            let mut n_tot = 0usize;
            for gv in per_game_vals {
                if !gv.is_empty() {
                    n_tot += gv.len();
                    g_means.push(gv.iter().sum::<f64>() / gv.len() as f64);
                }
            }
            let g_act = g_means.len();
            if g_act == 0 {
                return (0, 0, 0.0, 0.0);
            }
            let mean = g_means.iter().sum::<f64>() / g_act as f64;
            let se = if g_act > 1 {
                let var = g_means.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (g_act as f64 - 1.0);
                (var / g_act as f64).sqrt()
            } else {
                0.0
            };
            (g_act, n_tot, mean, se)
        };

        let report_decomp = |label: &str, pred: &dyn Fn(&StepRec) -> bool| {
            let mut pg_tot = Vec::new();
            let mut pg_pl = Vec::new();
            let mut pg_sp = Vec::new();
            let mut pg_qu = Vec::new();
            for gt in &trajs {
                let mut vt = Vec::new();
                let mut vp = Vec::new();
                let mut vs = Vec::new();
                let mut vq = Vec::new();
                for s in &gt.steps {
                    if pred(s) {
                        vt.push(s.delta);
                        vp.push(s.d_place);
                        vs.push(s.d_spawn);
                        vq.push(s.d_queue);
                    }
                }
                pg_tot.push(vt);
                pg_pl.push(vp);
                pg_sp.push(vs);
                pg_qu.push(vq);
            }
            let (g_act, n_st, mt, set) = cluster_stats(&pg_tot);
            let (_, _, mp, sep) = cluster_stats(&pg_pl);
            let (_, _, ms, ses) = cluster_stats(&pg_sp);
            let (_, _, mq, seq) = cluster_stats(&pg_qu);
            println!(
                "  {:28} | G={:2} n={:4} | total={:+6.2}±{:4.2} | place={:+6.2}±{:4.2} | spawn={:+6.2}±{:4.2} | queue={:+6.2}±{:4.2}",
                label, g_act, n_st, mt, set, mp, sep, ms, ses, mq, seq
            );
        };

        println!("=== Part 1: Exact Searcher-Encoding Causal TD Decomposition [CPW=OFF, G={} games, wall={:.1}s] ===", trajs.len(), wall_s);
        println!("  (All SEs are Game-Clustered across G independent games; delta = d_place + d_spawn + d_queue)");
        report_decomp("ALL transitions", &|_| true);
        println!("  -- Joint Stratification (n_spawn, ds, lines) --");
        report_decomp("sp=0, lines=0 (stack)", &|s| s.n_spawn == 0 && s.lines == 0);
        report_decomp("sp=0, ds>0 (no-spawn ds)", &|s| s.n_spawn == 0 && s.ds > 0);
        report_decomp("sp=0, nds>0 (non-ds clr)", &|s| s.n_spawn == 0 && s.lines > 0 && s.ds == 0);
        report_decomp("sp=1, ds=1", &|s| s.n_spawn == 1 && s.ds == 1);
        report_decomp("sp=1, ds>=2", &|s| s.n_spawn == 1 && s.ds >= 2);
        report_decomp("sp>=2, ds>=2", &|s| s.n_spawn >= 2 && s.ds >= 2);
        println!("  -- Spawn Events (n_spawn>=1) by rem_g & Board Height --");
        report_decomp("sp>=1, rem_g>60 (early)", &|s| s.n_spawn >= 1 && s.rem_g > 60);
        report_decomp("sp>=1, rem_g 31..=60 (mid)", &|s| s.n_spawn >= 1 && s.rem_g > 30 && s.rem_g <= 60);
        report_decomp("sp>=1, rem_g<=30 (late)", &|s| s.n_spawn >= 1 && s.rem_g <= 30);
        report_decomp("sp>=1, rows<=8", &|s| s.n_spawn >= 1 && s.rows <= 8);
        report_decomp("sp>=1, rows 9..=11", &|s| s.n_spawn >= 1 && s.rows >= 9 && s.rows <= 11);
        report_decomp("sp>=1, rows>=12", &|s| s.n_spawn >= 1 && s.rows >= 12);
        println!("  -- Multi-Step Per-Ply Drift & Global Calibration (Game-Clustered SE) --");
        for (ki, &k) in [1usize, 2, 4, 8].iter().enumerate() {
            let pg: Vec<Vec<f64>> = trajs.iter().map(|gt| gt.k_drifts[ki].clone()).collect();
            let (ga, ns, m, se) = cluster_stats(&pg);
            println!("  k={} per-ply drift           | G={:2} n={:4} | mean={:+6.2} ± {:4.2} cp/ply", k, ga, ns, m, se);
        }
        {
            let pg: Vec<Vec<f64>> = trajs.iter().map(|gt| gt.cal_errs.clone()).collect();
            let (ga, ns, m, se) = cluster_stats(&pg);
            println!("  V_bc4(s_t) - 100*(T-t)       | G={:2} n={:4} | mean={:+7.2} ± {:5.2} cp", ga, ns, m, se);
        }

        // Part 2: Non-Circular Candidate Pruning Recall (Fair minimum visits to ALL legal root cands!)
        let mut audit_states = Vec::new();
        for gt in &trajs {
            audit_states.extend(gt.audit_states.iter().cloned());
        }
        let n_st = audit_states.len().min(45);
        audit_states.truncate(n_st);
        println!("\n=== Part 2: Fair Non-Circular Candidate Pruning Recall (root_max=64, min_visits=40/cand, s=3000, CPW=OFF, n={}) ===", n_st);
        let mut searcher = IsMctsSearcher::new_srs();
        let mut rec_top16 = 0usize;
        let mut rec_top10 = 0usize;
        let mut tail_beats_0 = 0usize;
        let mut tail_beats_25 = 0usize;
        let mut tail_beats_50 = 0usize;
        let mut q_gap_sum = 0.0f64;
        let mut tot_cands = 0usize;

        for (snap, ctx) in &audit_states {
            let mut cfg_fair = base_m.clone();
            cfg_fair.simulations = 3000;
            cfg_fair.max_depth = 16;
            cfg_fair.root_max_actions = 64;
            cfg_fair.root_min_visits_per_action = 40;
            cfg_fair.backup_mode = 1;
            cfg_fair.split_tail_preview = false;
            cfg_fair.use_endgame_solver = false;
            cfg_fair.use_transposition = true;
            cfg_fair.dag_propagate_parents = true;
            cfg_fair.cpw_alpha = 0.0;
            let r = searcher.search_with_ctx(snap, *ctx, &cfg_fair);
            tot_cands += r.root_candidates.len();
            // Rank by 1-ply linear prior descending
            let mut by_prior = r.root_candidates.clone();
            by_prior.sort_by(|a, b| b.3.total_cmp(&a.3));
            let best_all = r
                .root_candidates
                .iter()
                .filter(|x| x.1 >= 40)
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .unwrap();
            let best_top16_q = by_prior
                .iter()
                .take(16)
                .filter(|x| x.1 >= 40)
                .map(|x| x.2)
                .fold(f64::INFINITY, f64::min);
            let rank = by_prior
                .iter()
                .position(|x| x.0.did_hold == best_all.0.did_hold && x.0.tf == best_all.0.tf)
                .unwrap_or(99);
            if rank < 16 { rec_top16 += 1; }
            if rank < 10 { rec_top10 += 1; }
            let gap = best_top16_q - best_all.2; // > 0 means tail beat top-16!
            if gap > 1e-6 { tail_beats_0 += 1; }
            if gap > 25.0 { tail_beats_25 += 1; }
            if gap > 50.0 { tail_beats_50 += 1; }
            q_gap_sum += gap.max(0.0);
        }
        println!(
            "  Avg legal cands={:.1} | Fair Best-Q recall: top-16={:.1}% ({}/{}), top-10={:.1}% ({}/{})",
            tot_cands as f64 / n_st as f64,
            100.0 * rec_top16 as f64 / n_st as f64, rec_top16, n_st,
            100.0 * rec_top10 as f64 / n_st as f64, rec_top10, n_st
        );
        println!(
            "  Tail (>top-16) beats top-16: >0cp={:.1}% ({}/{}), >25cp={:.1}% ({}/{}), >50cp={:.1}% ({}/{}) | mean Q regret={:.2} cp",
            100.0 * tail_beats_0 as f64 / n_st as f64, tail_beats_0, n_st,
            100.0 * tail_beats_25 as f64 / n_st as f64, tail_beats_25, n_st,
            100.0 * tail_beats_50 as f64 / n_st as f64, tail_beats_50, n_st,
            q_gap_sum / n_st as f64
        );
        return;
    }

    if mode == "nocpw_diag" {
        let eval_v_bc4 = |snap: &blockfish::ai::Snapshot, g_rows: u16, rem_g: u16, bmask: u8| -> f64 {
            let fb = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
            let q_len = snap.queue.len().min(6);
            let mut vis = [0u8; 6];
            for i in 0..q_len {
                vis[i] = color_to_idx(snap.queue[i]) as u8;
            }
            let hold = snap.hold.map(|c| color_to_idx(c) as u8);
            IsMctsSearcher::eval_board_v_bc4(&sm, &fb, rem_g, hold, &vis[..q_len], bmask)
        };

        // Part A & B: Play 10 full CPW-OFF games (30001..=30010, s=1200) to collect:
        //   - Same-path 1-step & k-step TD residuals stratified by spawn, clear, and board height
        //   - 45 midgame states (from 30001..=30003) for CPW-OFF root action stability & recall audit
        println!("=== Part 1: Same-Path TD Residual delta_t = (100 + V_bc4(s_t+1)) - V_bc4(s_t) [CPW=OFF, TruncTailApprox] ===");
        #[derive(Default)]
        struct Stat { n: usize, sum: f64, sum2: f64 }
        impl Stat {
            fn push(&mut self, x: f64) { self.n += 1; self.sum += x; self.sum2 += x * x; }
            fn report(&self, label: &str) {
                if self.n == 0 {
                    println!("  {:28}: n=   0", label);
                    return;
                }
                let m = self.sum / self.n as f64;
                let var = if self.n > 1 {
                    ((self.sum2 - self.n as f64 * m * m) / (self.n as f64 - 1.0)).max(0.0)
                } else { 0.0 };
                let sd = var.sqrt();
                let se = sd / (self.n as f64).sqrt();
                println!("  {:28}: n={:4}  mean={:+7.2} cp  SE={:5.2}  SD={:6.2}", label, self.n, m, se, sd);
            }
        }
        let mut st_all = Stat::default();
        let mut st_sp0 = Stat::default();
        let mut st_sp1 = Stat::default();
        let mut st_sp2 = Stat::default();
        let mut st_clr0 = Stat::default();
        let mut st_ds = Stat::default();
        let mut st_nds = Stat::default();
        let mut st_h_lo = Stat::default();
        let mut st_h_mid = Stat::default();
        let mut st_h_hi = Stat::default();
        let mut st_h_dan = Stat::default();
        let mut st_k = [Stat::default(), Stat::default(), Stat::default(), Stat::default()]; // k=1,2,4,8
        let mut st_cal = Stat::default(); // V_bc4(s_t) - 100*(T - t)
        let mut audit_states = Vec::new();

        let mut roll_cfg = base_m.clone();
        roll_cfg.simulations = 1200;
        roll_cfg.max_depth = 16;
        roll_cfg.backup_mode = 1;
        roll_cfg.split_tail_preview = false;
        roll_cfg.use_endgame_solver = true;
        roll_cfg.use_transposition = true;
        roll_cfg.dag_propagate_parents = true;
        roll_cfg.cpw_alpha = 0.0;

        let mut searcher = IsMctsSearcher::new_srs();
        for &sd in &seeds {
            let mut game_cfg = BSConfig::default();
            game_cfg.garbage.total_lines = Some(100);
            game_cfg.prng_seed = Some(sd);
            let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
            let mut bt = BagTracker::new();
            let mut ds_tot = 0usize;
            let mut ply = 0usize;
            let mut traj_v: Vec<f64> = Vec::new();
            let mut traj_meta: Vec<(usize, usize, usize, u8)> = Vec::new(); // (n_spawn, lines, ds, rows_before)

            while ds_tot < 100 && stacker.current_piece_type().is_some() && ply < 350 {
                let snap = stacker.snapshot().unwrap();
                let g_rows = garbage_rows(&stacker);
                let rem_g = 100usize.saturating_sub(ds_tot) as u16;
                let bmask = bt.observe(snap.hold, &snap.queue[..snap.queue.len().min(6)]);
                let fb_before = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
                let v_before = eval_v_bc4(&snap, g_rows, rem_g, bmask);
                let ctx = GameContext {
                    garbage_rows: Some(g_rows),
                    remaining_garbage: Some(rem_g),
                    next_bag_mask: Some(bmask),
                };
                if sd <= seeds[0] + 2 && ply % 10 == 5 && rem_g > 12 {
                    audit_states.push((snap.clone(), ctx));
                }
                let r = searcher.search_with_ctx(&snap, ctx, &roll_cfg);
                if r.inputs.is_empty() { break; }
                let mut ins = r.inputs;
                ins.pop();
                stacker.run(ins);
                let (lines, ds) = stacker.hard_drop();
                ds_tot += ds;
                let g_after = garbage_rows(&stacker);
                let g_no_spawn = (g_rows as usize).saturating_sub(ds);
                let n_spawn = (g_after as usize).saturating_sub(g_no_spawn);
                traj_v.push(v_before);
                traj_meta.push((n_spawn, lines, ds, fb_before.rows));
                ply += 1;
            }
            if ds_tot >= 100 && traj_v.len() >= 10 {
                let t_tot = traj_v.len();
                for t in 0..t_tot {
                    st_cal.push(traj_v[t] - 100.0 * ((t_tot - t) as f64));
                }
                for t in 0..(t_tot - 1) {
                    let delta = (100.0 + traj_v[t + 1]) - traj_v[t];
                    let (nsp, lines, ds, rows) = traj_meta[t];
                    st_all.push(delta);
                    if nsp == 0 { st_sp0.push(delta); }
                    else if nsp == 1 { st_sp1.push(delta); }
                    else { st_sp2.push(delta); }
                    if lines == 0 { st_clr0.push(delta); }
                    else if ds > 0 { st_ds.push(delta); }
                    else { st_nds.push(delta); }
                    if rows <= 6 { st_h_lo.push(delta); }
                    else if rows <= 10 { st_h_mid.push(delta); }
                    else if rows <= 13 { st_h_hi.push(delta); }
                    else { st_h_dan.push(delta); }
                }
                for (ki, &k) in [1usize, 2, 4, 8].iter().enumerate() {
                    for t in 0..t_tot.saturating_sub(k) {
                        let dk = (100.0 * k as f64 + traj_v[t + k]) - traj_v[t];
                        st_k[ki].push(dk / (k as f64)); // per-ply drift
                    }
                }
            }
        }
        st_all.report("ALL transitions (1-step)");
        st_cal.report("V_bc4(s_t) - 100*(T-t)");
        println!("  -- Stratified by Garbage Spawn --");
        st_sp0.report("n_spawn == 0");
        st_sp1.report("n_spawn == 1");
        st_sp2.report("n_spawn >= 2");
        println!("  -- Stratified by Line Clear / Downstack --");
        st_clr0.report("lines == 0");
        st_ds.report("ds > 0 (downstack)");
        st_nds.report("lines > 0 && ds == 0 (nds)");
        println!("  -- Stratified by Board Height (rows before move) --");
        st_h_lo.report("rows <= 6");
        st_h_mid.report("rows 7..=10");
        st_h_hi.report("rows 11..=13");
        st_h_dan.report("rows >= 14");
        println!("  -- Multi-Step Per-Ply TD Residual ((k*100 + V(t+k) - V(t))/k) --");
        for (ki, &k) in [1usize, 2, 4, 8].iter().enumerate() {
            st_k[ki].report(&format!("k={} per-ply drift", k));
        }

        // Part 2: CPW-OFF Root Action Stability (backup_mode=1 and backup_mode=4) + Candidate Pruning Recall
        let n_st = audit_states.len().min(45);
        audit_states.truncate(n_st);
        println!("\n=== Part 2: CPW-OFF Root Action Stability (n={} identical states, 1200 vs 2400 vs 4800) ===", n_st);
        for &(bm, label) in &[(1u8, "B1_BellMin"), (4u8, "B4_VisitW")] {
            let mut chg_12_24 = 0usize;
            let mut chg_24_48 = 0usize;
            let mut chg_12_48 = 0usize;
            let mut top3_ov = 0.0f64;
            let mut rho_sum = 0.0f64;
            let mut rho_cnt = 0usize;
            for (snap, ctx) in &audit_states {
                let mut res_by_s = Vec::new();
                for &sims in &[1200usize, 2400, 4800] {
                    let mut cfg = base_m.clone();
                    cfg.simulations = sims;
                    cfg.max_depth = 16;
                    cfg.backup_mode = bm;
                    cfg.split_tail_preview = false;
                    cfg.use_endgame_solver = false;
                    cfg.use_transposition = true;
                    cfg.dag_propagate_parents = true;
                    cfg.cpw_alpha = 0.0;
                    let r = searcher.search_with_ctx(snap, *ctx, &cfg);
                    let mut by_q = r.root_candidates.clone();
                    by_q.sort_by(|a, b| a.2.total_cmp(&b.2));
                    res_by_s.push((r.inputs, by_q));
                }
                if res_by_s[0].0 != res_by_s[1].0 { chg_12_24 += 1; }
                if res_by_s[1].0 != res_by_s[2].0 { chg_24_48 += 1; }
                if res_by_s[0].0 != res_by_s[2].0 { chg_12_48 += 1; }
                let t3_a: Vec<_> = res_by_s[0].1.iter().take(3).map(|x| (x.0.did_hold, x.0.tf)).collect();
                let t3_b: Vec<_> = res_by_s[2].1.iter().take(3).map(|x| (x.0.did_hold, x.0.tf)).collect();
                top3_ov += (t3_a.iter().filter(|x| t3_b.contains(x)).count() as f64) / 3.0;
                let mut ra_v = Vec::new();
                let mut rb_v = Vec::new();
                for (ra, ca) in res_by_s[0].1.iter().enumerate() {
                    let key = (ca.0.did_hold, ca.0.tf);
                    if let Some(rb) = res_by_s[2].1.iter().position(|cb| (cb.0.did_hold, cb.0.tf) == key) {
                        ra_v.push(ra as f64);
                        rb_v.push(rb as f64);
                    }
                }
                let k = ra_v.len();
                if k >= 3 {
                    let d2: f64 = ra_v.iter().zip(&rb_v).map(|(a, b)| (a - b).powi(2)).sum();
                    rho_sum += 1.0 - (6.0 * d2) / ((k as f64) * ((k * k - 1) as f64));
                    rho_cnt += 1;
                }
            }
            println!(
                "  {:12}: chg 1200->2400={:4.1}% ({:2}/{}) | 2400->4800={:4.1}% ({:2}/{}) | 1200->4800={:4.1}% ({:2}/{}) | Top3_ov={:.1}% | Spearman={:.3}",
                label,
                100.0 * chg_12_24 as f64 / n_st as f64, chg_12_24, n_st,
                100.0 * chg_24_48 as f64 / n_st as f64, chg_24_48, n_st,
                100.0 * chg_12_48 as f64 / n_st as f64, chg_12_48, n_st,
                100.0 * top3_ov / n_st as f64,
                rho_sum / rho_cnt.max(1) as f64
            );
        }

        // Part 3: Candidate Action Pruning Recall (root_max_actions=64 vs top-16 / top-10 linear prior)
        println!("\n=== Part 3: Candidate Pruning Recall (root_max_actions=64 @ s=2400 vs 1-ply linear top-16 / top-10) ===");
        let mut in_top16 = 0usize;
        let mut in_top10 = 0usize;
        let mut in_top16_by_v = 0usize;
        let mut total_cands = 0usize;
        for (snap, ctx) in &audit_states {
            let mut cfg64 = base_m.clone();
            cfg64.simulations = 2400;
            cfg64.max_depth = 16;
            cfg64.root_max_actions = 64;
            cfg64.backup_mode = 1;
            cfg64.split_tail_preview = false;
            cfg64.use_endgame_solver = false;
            cfg64.use_transposition = true;
            cfg64.dag_propagate_parents = true;
            cfg64.cpw_alpha = 0.0;
            let r64 = searcher.search_with_ctx(snap, *ctx, &cfg64);
            total_cands += r64.root_candidates.len();
            // Sort by prior descending (= exact 1-ply linear ranking!)
            let mut by_prior = r64.root_candidates.clone();
            by_prior.sort_by(|a, b| b.3.total_cmp(&a.3));
            // Best Q among visited >= max_v/4 (same rule as select_by_visits=false)
            let max_v = r64.root_candidates.iter().map(|x| x.1).max().unwrap_or(0);
            let min_req = (max_v / 4).max(1);
            let best_q_cand = r64.root_candidates.iter().filter(|x| x.1 >= min_req).min_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
            let best_v_cand = &r64.root_candidates[0]; // already sorted by visits desc
            let rank_q = by_prior.iter().position(|x| x.0.did_hold == best_q_cand.0.did_hold && x.0.tf == best_q_cand.0.tf).unwrap_or(99);
            let rank_v = by_prior.iter().position(|x| x.0.did_hold == best_v_cand.0.did_hold && x.0.tf == best_v_cand.0.tf).unwrap_or(99);
            if rank_q < 16 { in_top16 += 1; }
            if rank_q < 10 { in_top10 += 1; }
            if rank_v < 16 { in_top16_by_v += 1; }
        }
        println!(
            "  Avg legal root cands={:.1} | Best-Q recall in top-16={:.1}% ({}/{}), in top-10={:.1}% ({}/{}) | Most-visited recall in top-16={:.1}% ({}/{})",
            total_cands as f64 / n_st as f64,
            100.0 * in_top16 as f64 / n_st as f64, in_top16, n_st,
            100.0 * in_top10 as f64 / n_st as f64, in_top10, n_st,
            100.0 * in_top16_by_v as f64 / n_st as f64, in_top16_by_v, n_st
        );
        return;
    }

    if mode == "audit_all" {
        // Part A: Non-uniform P=[0.90, 0.05, 0.05], V=[0, 100, 100], exact E[V]=10.0
        println!("=== Part A: Non-Uniform Chance Tree P=[0.90, 0.05, 0.05], V=[0, 100, 100], exact E[V]=10.00 ===");
        let probs = [0.90f64, 0.05, 0.05];
        let vals = [0.0f64, 100.0, 100.0];
        let exact = 10.0f64;
        let next_u64 = |s: &mut u64| -> u64 {
            let mut x = *s;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *s = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        };
        let draw_nu = |s: &mut u64| -> usize {
            let u = ((next_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            if u < probs[0] { 0 } else if u < probs[0] + probs[1] { 1 } else { 2 }
        };
        let trials = 400usize;
        for &(label, use_old) in &[
            ("OLD_least_visited_CPW(k_max=2)", true),
            ("NEW_TrueSample_LeafEval_CPW(0.5,0.20)", false),
        ] {
            println!("  [{}]", label);
            for &n_sims in &[20usize, 100, 500, 2000] {
                let mut est_sum = 0.0f64;
                let mut sq_sum = 0.0f64;
                let mut freq = [0usize; 3];
                let mut unexp_cnt = 0usize;
                for tr in 0..trials {
                    let mut rng = 0x517cc1b727220a95u64
                        ^ ((tr as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15))
                        ^ ((n_sims as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                    let mut ch: Vec<(usize, u32)> = Vec::new();
                    let mut uq = 0.0f64;
                    for sim in 0..n_sims {
                        if use_old {
                            if ch.len() >= 2 {
                                let ci = if ch[0].1 <= ch[1].1 { 0 } else { 1 };
                                ch[ci].1 += 1;
                                freq[ch[ci].0] += 1;
                            } else {
                                let o = draw_nu(&mut rng);
                                freq[o] += 1;
                                if let Some(ci) = ch.iter().position(|&(oid, _)| oid == o) {
                                    ch[ci].1 += 1;
                                } else {
                                    ch.push((o, 1));
                                }
                            }
                        } else {
                            let o = draw_nu(&mut rng);
                            freq[o] += 1;
                            if let Some(ci) = ch.iter().position(|&(oid, _)| oid == o) {
                                ch[ci].1 += 1;
                            } else {
                                let k_max = (0.5 * ((sim + 1) as f64).powf(0.20)).ceil().max(1.0) as usize;
                                if ch.len() >= k_max && !ch.is_empty() {
                                    uq += vals[o];
                                    unexp_cnt += 1;
                                } else {
                                    ch.push((o, 1));
                                }
                            }
                        }
                    }
                    let num = uq + ch.iter().map(|&(o, n)| (n as f64) * vals[o]).sum::<f64>();
                    let qh = num / (n_sims as f64);
                    est_sum += qh;
                    sq_sum += (qh - exact).powi(2);
                }
                let m = est_sum / (trials as f64);
                let rmse = (sq_sum / (trials as f64)).sqrt();
                let tot = (trials * n_sims) as f64;
                println!(
                    "    N={:4}: freq=[{:.4},{:.4},{:.4}] E[V]={:6.2} bias={:+6.2} RMSE={:5.2} unexp%={:4.1}%",
                    n_sims,
                    freq[0] as f64 / tot,
                    freq[1] as f64 / tot,
                    freq[2] as f64 / tot,
                    m,
                    m - exact,
                    rmse,
                    100.0 * unexp_cnt as f64 / tot
                );
            }
        }

        // Part B: Audit backup_mode=4 root action change rate & root Q ranking across s=1200/2400/4800
        println!("\n=== Part B: backup_mode=4 Root Decision & Q-Ranking Stability (s=1200 vs 2400 vs 4800) ===");
        let mut states = Vec::new();
        for &sd in &[30001u64, 30002, 30003] {
            let mut game_cfg = BSConfig::default();
            game_cfg.garbage.total_lines = Some(100);
            game_cfg.prng_seed = Some(sd);
            let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
            let mut searcher = IsMctsSearcher::new_srs();
            let mut bt = BagTracker::new();
            let mut ds_tot = 0usize;
            let mut ply = 0usize;
            let mut roll_cfg = base_m.clone();
            roll_cfg.simulations = 800;
            roll_cfg.use_endgame_solver = true;
            roll_cfg.use_transposition = true;
            while ds_tot < 100 && stacker.current_piece_type().is_some() && ply < 180 {
                let snap = stacker.snapshot().unwrap();
                let g_rows = garbage_rows(&stacker);
                let rem_g = 100usize.saturating_sub(ds_tot) as u16;
                let bmask = bt.observe(snap.hold, &snap.queue[..snap.queue.len().min(6)]);
                let ctx = GameContext {
                    garbage_rows: Some(g_rows),
                    remaining_garbage: Some(rem_g),
                    next_bag_mask: Some(bmask),
                };
                if ply % 10 == 5 && rem_g > 12 {
                    states.push((snap.clone(), ctx));
                }
                let r = searcher.search_with_ctx(&snap, ctx, &roll_cfg);
                if r.inputs.is_empty() { break; }
                let mut ins = r.inputs;
                ins.pop();
                stacker.run(ins);
                let (_l, ds) = stacker.hard_drop();
                ds_tot += ds;
                ply += 1;
            }
        }
        let n_st = states.len().min(45);
        states.truncate(n_st);
        let mut searcher = IsMctsSearcher::new_srs();
        let mut chg_12_24 = 0usize;
        let mut chg_24_48 = 0usize;
        let mut chg_12_48 = 0usize;
        let mut top3_ov_12_48 = 0.0f64;
        let mut spearman_12_48 = 0.0f64;
        let mut spearman_cnt = 0usize;

        for (snap, ctx) in &states {
            let mut res_by_s = Vec::new();
            for &sims in &[1200usize, 2400, 4800] {
                let mut cfg = base_m.clone();
                cfg.simulations = sims;
                cfg.max_depth = 16;
                cfg.backup_mode = 4;
                cfg.split_tail_preview = false;
                cfg.use_endgame_solver = false;
                cfg.use_transposition = true;
                cfg.dag_propagate_parents = true;
                cfg.cpw_c = 1.0;
                cfg.cpw_alpha = 0.5;
                let r = searcher.search_with_ctx(snap, *ctx, &cfg);
                // Sort root candidates by Q ascending to inspect Q ranking
                let mut by_q = r.root_candidates.clone();
                by_q.sort_by(|a, b| a.2.total_cmp(&b.2));
                res_by_s.push((r.inputs, by_q));
            }
            if res_by_s[0].0 != res_by_s[1].0 { chg_12_24 += 1; }
            if res_by_s[1].0 != res_by_s[2].0 { chg_24_48 += 1; }
            if res_by_s[0].0 != res_by_s[2].0 { chg_12_48 += 1; }
            // Top-3 Q overlap between s=1200 and s=4800
            let t3_a: Vec<_> = res_by_s[0].1.iter().take(3).map(|x| (x.0.did_hold, x.0.tf)).collect();
            let t3_b: Vec<_> = res_by_s[2].1.iter().take(3).map(|x| (x.0.did_hold, x.0.tf)).collect();
            let ov = t3_a.iter().filter(|x| t3_b.contains(x)).count();
            top3_ov_12_48 += (ov as f64) / 3.0;
            // Spearman rank correlation on common root candidates
            let mut ranks_a = Vec::new();
            let mut ranks_b = Vec::new();
            for (ra, ca) in res_by_s[0].1.iter().enumerate() {
                let key = (ca.0.did_hold, ca.0.tf);
                if let Some(rb) = res_by_s[2].1.iter().position(|cb| (cb.0.did_hold, cb.0.tf) == key) {
                    ranks_a.push(ra as f64);
                    ranks_b.push(rb as f64);
                }
            }
            let k = ranks_a.len();
            if k >= 3 {
                let d2: f64 = ranks_a.iter().zip(&ranks_b).map(|(a, b)| (a - b).powi(2)).sum();
                let rho = 1.0 - (6.0 * d2) / ((k as f64) * ((k * k - 1) as f64));
                spearman_12_48 += rho;
                spearman_cnt += 1;
            }
        }
        println!(
            "  States audited: n={} | Root action change rate: 1200->2400={:.1}% ({}/{}), 2400->4800={:.1}% ({}/{}), 1200->4800={:.1}% ({}/{})",
            n_st,
            100.0 * chg_12_24 as f64 / n_st as f64, chg_12_24, n_st,
            100.0 * chg_24_48 as f64 / n_st as f64, chg_24_48, n_st,
            100.0 * chg_12_48 as f64 / n_st as f64, chg_12_48, n_st
        );
        println!(
            "  Root Q-ranking (1200 vs 4800): Top-3 overlap={:.1}% | mean Spearman rho={:.3}",
            100.0 * top3_ov_12_48 / n_st as f64,
            spearman_12_48 / (spearman_cnt.max(1) as f64)
        );
        return;
    }

    if mode == "leafcpw20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, split_tail, sims, cpw_c, cpw_a, tc, ta) in &[
            ("TruncTailApprox_noCPW_s2400", false, 2400usize, 1.0f64, 0.0f64, 0.5f64, 0.0f64),
            ("TruncTailApprox_LeafCPW_s2400", false, 2400, 1.0, 0.5, 0.5, 0.0),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.split_tail_preview = split_tail;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = cpw_c;
            cfg.cpw_alpha = cpw_a;
            cfg.cpw_tail_c = tc;
            cfg.cpw_tail_alpha = ta;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "leafcpw20_fullp5" {
        for &(name, split_tail, sims, cpw_c, cpw_a, tc, ta) in &[
            ("TruncTailApprox_LeafCPW_s3000_eqW", false, 3000usize, 1.0f64, 0.5f64, 0.5f64, 0.0f64),
            ("FullP5Disclosure_LeafCPW_s2400", true, 2400, 1.0, 0.5, 0.35, 0.20),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.split_tail_preview = split_tail;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = cpw_c;
            cfg.cpw_alpha = cpw_a;
            cfg.cpw_tail_c = tc;
            cfg.cpw_tail_alpha = ta;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, None);
        }
        return;
    }

    if mode == "cpw20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, split_tail, sims, cpw_c, cpw_a) in &[
            ("A_trunc_noCPW_s2400", false, 2400usize, 1.0f64, 0.0f64),
            ("B_trunc_CPW_1.0_0.5", false, 2400, 1.0, 0.5),
            ("C_fullP5_CPW_1.0_0.5", true, 2400, 1.0, 0.5),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.split_tail_preview = split_tail;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = cpw_c;
            cfg.cpw_alpha = cpw_a;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "cpw20_part2" {
        for &(name, split_tail, sims, cpw_c, cpw_a) in &[
            ("C_fullP5_CPW_1.0_0.5", true, 2400usize, 1.0f64, 0.5f64),
            ("B_trunc_CPW_s1900_eqW", false, 1900, 1.0, 0.5),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.split_tail_preview = split_tail;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = cpw_c;
            cfg.cpw_alpha = cpw_a;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, None);
        }
        return;
    }

    if mode == "fullp5_sep" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, tc, ta) in &[
            ("C1_fullP5_sepCPW_0.5_0.25", 0.5f64, 0.25f64),
            ("C2_fullP5_sepCPW_0.35_0.20", 0.35, 0.20),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = 2400;
            cfg.split_tail_preview = true;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = 1.0;
            cfg.cpw_alpha = 0.5;
            cfg.cpw_tail_c = tc;
            cfg.cpw_tail_alpha = ta;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "scale10" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sims) in &[
            ("S1200_trunc_CPW_d16", 1200usize),
            ("S2400_trunc_CPW_d16", 2400),
            ("S4800_trunc_CPW_d16", 4800),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = 1.0;
            cfg.cpw_alpha = 0.5;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "scale10_vw" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sims) in &[
            ("S1200_VW_CPW_d16", 1200usize),
            ("S2400_VW_CPW_d16", 2400),
            ("S4800_VW_CPW_d16", 4800),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_depth = 16;
            cfg.backup_mode = 4;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            cfg.dag_propagate_parents = true;
            cfg.cpw_c = 1.0;
            cfg.cpw_alpha = 0.5;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "expecti_cal" {
        let mut ref_cfg = base_m.clone();
        ref_cfg.simulations = 2400;
        ref_cfg.steady_g4 = true;
        ref_cfg.use_endgame_solver = true;
        ref_cfg.use_transposition = true;
        ref_cfg.dag_propagate_parents = true;
        ref_cfg.cpw_alpha = 0.0;
        let (ref_res, ref_wall) = run_parallel(&seeds, |s| play_ismcts_seed(s, &ref_cfg));
        summarize("G4Approx_ISMCTS_s2400", &ref_res, ref_wall, None);

        for &(name, steady_g4, bw, mpr, det_d, mbpr, root_a, post_w, fixed_h) in &[
            ("EB_G4_d6_H6_b48_m3", true, 48usize, 8usize, 6usize, 3usize, 16usize, 4usize, Some(6usize)),
            ("EB_G4_d6_H7_b48_m3", true, 48, 8, 6, 3, 16, 4, Some(7usize)),
            ("EB_G4_d6_H7_b64_m4", true, 64, 10, 6, 4, 16, 4, Some(7usize)),
            ("EB_G4_d6_H7_b96_m4", true, 96, 12, 6, 4, 16, 4, Some(7usize)),
        ] {
            let cfg = ExpectiBeamConfig {
                beam_width: bw,
                max_per_root: mpr,
                max_det_depth: det_d,
                max_boundaries_per_root: mbpr,
                root_max_actions: root_a,
                post_plies: 1,
                post_width: post_w,
                crn_worlds: 9,
                steady_g4,
                use_endgame_solver: true,
                full_mlp_prefix: true,
                fixed_horizon: fixed_h,
                spatial_model: Some(sm.clone()),
                ..Default::default()
            };
            let (res, wall_s) = run_parallel(&seeds, |s| play_expecti_seed(s, &cfg));
            summarize(name, &res, wall_s, Some(&ref_res));
        }
        return;
    }

    if mode == "hunt161" {
        // Bold exploration toward <=161 pieces (Legal p=5, zero peeking):
        // Tests 7 genuinely different search/objective levers on dev20 (s=800 fast sweep):
        // 1. Baseline, 2. Risk-Seeking Optimistic (+beta), 3. Risk-Averse CVaR-like (-beta),
        // 4. Conservation-of-Minos NDS Penalty, 5. Height-Agnostic Endgame Tunneling,
        // 6. Deep-Laser Narrow Search (a=5, d=18, c=0.8), 7. Aggressive Step-Cost (130 cp).
        let mut base = base_m.clone();
        base.simulations = 800;
        base.steady_g4 = true;
        base.use_endgame_solver = true;
        base.use_transposition = true;
        base.dag_propagate_parents = true;
        base.cpw_alpha = 0.0;

        let mut c_opt = base.clone();
        c_opt.risk_beta = 0.015;

        let mut c_cvar = base.clone();
        c_cvar.risk_beta = -0.010;

        let mut c_nds = base.clone();
        c_nds.nds_penalty_cp = 45.0;

        let mut c_tun = base.clone();
        c_tun.endgame_tunnel_rem_g = 18;

        let mut c_laser = base.clone();
        c_laser.max_actions = 5;
        c_laser.max_depth = 18;
        c_laser.c_puct = 0.8;

        let mut c_step = base.clone();
        c_step.step_cost_cp = 130.0;

        let configs: Vec<(&str, IsMctsConfig)> = vec![
            ("1_Base_s800", base),
            ("2_RiskSeek_b+0.015", c_opt),
            ("3_RiskAverse_b-0.010", c_cvar),
            ("4_NDS_Pen+45cp", c_nds),
            ("5_EndgameTunnel_r18", c_tun),
            ("6_DeepLaser_a5_d18_c0.8", c_laser),
            ("7_FastStep_130cp", c_step),
        ];

        let mut ref_res: Option<Vec<GameRes>> = None;
        for (name, cfg) in &configs {
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            let mut ok: Vec<usize> = res.iter().filter(|r| !r.topout).map(|r| r.pieces).collect();
            ok.sort_unstable();
            if !ok.is_empty() {
                let p10 = ok[(ok.len() / 10).min(ok.len() - 1)];
                let p25 = ok[(ok.len() / 4).min(ok.len() - 1)];
                let p50 = ok[ok.len() / 2];
                let sd = {
                    let m = ok.iter().sum::<usize>() as f64 / ok.len() as f64;
                    (ok.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / ok.len().max(1) as f64).sqrt()
                };
                println!("  tail: min={} P10={} P25={} P50={} SD={:.2}", ok[0], p10, p25, p50, sd);
            }
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "hunt161_step" {
        let mut base = base_m.clone();
        base.simulations = 1200;
        base.steady_g4 = true;
        base.use_endgame_solver = true;
        base.use_transposition = true;
        base.dag_propagate_parents = true;
        base.cpw_alpha = 0.0;

        let mut c140 = base.clone();
        c140.step_cost_cp = 140.0;

        let mut c170 = base.clone();
        c170.step_cost_cp = 170.0;

        let mut c200 = base.clone();
        c200.step_cost_cp = 200.0;

        let mut c140_opt = c140.clone();
        c140_opt.risk_beta = 0.020;

        let configs: Vec<(&str, IsMctsConfig)> = vec![
            ("1_Base_s1200_step100", base),
            ("2_Step140_s1200", c140),
            ("3_Step170_s1200", c170),
            ("4_Step200_s1200", c200),
            ("5_Step140_Opt+0.02_s1200", c140_opt),
        ];

        let mut ref_res: Option<Vec<GameRes>> = None;
        for (name, cfg) in &configs {
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            let mut ok: Vec<usize> = res.iter().filter(|r| !r.topout).map(|r| r.pieces).collect();
            ok.sort_unstable();
            if !ok.is_empty() {
                let p10 = ok[(ok.len() / 10).min(ok.len() - 1)];
                let p25 = ok[(ok.len() / 4).min(ok.len() - 1)];
                let p50 = ok[ok.len() / 2];
                let sd = {
                    let m = ok.iter().sum::<usize>() as f64 / ok.len() as f64;
                    (ok.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / ok.len().max(1) as f64).sqrt()
                };
                println!("  tail: min={} P10={} P25={} P50={} SD={:.2}", ok[0], p10, p25, p50, sd);
            }
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "hunt161_lowstep" {
        let mut base = base_m.clone();
        base.simulations = 1200;
        base.steady_g4 = true;
        base.use_endgame_solver = true;
        base.use_transposition = true;
        base.dag_propagate_parents = true;
        base.cpw_alpha = 0.0;

        let mut c85 = base.clone();
        c85.step_cost_cp = 85.0;

        let mut c75 = base.clone();
        c75.step_cost_cp = 75.0;

        let mut c85_r025 = c85.clone();
        c85_r025.risk_beta = 0.025;

        let mut c85_r060 = c85.clone();
        c85_r060.risk_beta = 0.060;

        let configs: Vec<(&str, IsMctsConfig)> = vec![
            ("1_Base_s1200_step100", base),
            ("2_Step85_s1200", c85),
            ("3_Step75_s1200", c75),
            ("4_Step85_Opt+0.025", c85_r025),
            ("5_Step85_Opt+0.060", c85_r060),
        ];

        let mut ref_res: Option<Vec<GameRes>> = None;
        for (name, cfg) in &configs {
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            let mut ok: Vec<usize> = res.iter().filter(|r| !r.topout).map(|r| r.pieces).collect();
            ok.sort_unstable();
            if !ok.is_empty() {
                let p10 = ok[(ok.len() / 10).min(ok.len() - 1)];
                let p25 = ok[(ok.len() / 4).min(ok.len() - 1)];
                let p50 = ok[ok.len() / 2];
                let sd = {
                    let m = ok.iter().sum::<usize>() as f64 / ok.len() as f64;
                    (ok.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / ok.len().max(1) as f64).sqrt()
                };
                println!("  tail: min={} P10={} P25={} P50={} SD={:.2}", ok[0], p10, p25, p50, sd);
            }
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "hunt161_pure_nds" {
        let mut base = base_m.clone();
        base.simulations = 1200;
        base.steady_g4 = true;
        base.use_endgame_solver = true;
        base.use_transposition = true;
        base.dag_propagate_parents = true;
        base.cpw_alpha = 0.0;

        let mut c40 = base.clone();
        c40.pure_nds_only = true;
        c40.nds_penalty_cp = 40.0;

        let mut c80 = base.clone();
        c80.pure_nds_only = true;
        c80.nds_penalty_cp = 80.0;

        let mut c130 = base.clone();
        c130.pure_nds_only = true;
        c130.nds_penalty_cp = 130.0;

        let configs: Vec<(&str, IsMctsConfig)> = vec![
            ("1_Base_s1200_pureNDS0", base),
            ("2_PureNDS_40cp_s1200", c40),
            ("3_PureNDS_80cp_s1200", c80),
            ("4_PureNDS_130cp_s1200", c130),
        ];

        let mut ref_res: Option<Vec<GameRes>> = None;
        for (name, cfg) in &configs {
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            let mut ok: Vec<usize> = res.iter().filter(|r| !r.topout).map(|r| r.pieces).collect();
            ok.sort_unstable();
            if !ok.is_empty() {
                let p10 = ok[(ok.len() / 10).min(ok.len() - 1)];
                let p25 = ok[(ok.len() / 4).min(ok.len() - 1)];
                let p50 = ok[ok.len() / 2];
                let sd = {
                    let m = ok.iter().sum::<usize>() as f64 / ok.len() as f64;
                    (ok.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / ok.len().max(1) as f64).sqrt()
                };
                println!("  tail: min={} P10={} P25={} P50={} SD={:.2}", ok[0], p10, p25, p50, sd);
            }
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "expecti_diag" {
        let mut ref_cfg = base_m.clone();
        ref_cfg.simulations = 2400;
        ref_cfg.steady_g4 = true;
        ref_cfg.use_endgame_solver = true;
        ref_cfg.use_transposition = true;
        ref_cfg.dag_propagate_parents = true;
        ref_cfg.cpw_alpha = 0.0;
        let (ref_res, ref_wall) = run_parallel(&seeds, |s| play_ismcts_seed(s, &ref_cfg));
        summarize("G4Approx_ISMCTS_s2400", &ref_res, ref_wall, None);

        for &(name, bw, mpr, mbpr, pw, step_cp) in &[
            ("EB_G4_d6_H7_b64_m4_s100", 64usize, 10usize, 4usize, 4usize, 100.0f64),
            ("EB_G4_d6_H7_b64_m4_s87.5", 64, 10, 4, 4, 87.5),
            ("EB_G4_d6_H7_b96_m8_pw6_s100", 96, 12, 8, 6, 100.0),
            ("EB_G4_d6_H7_b96_m8_pw6_s87.5", 96, 12, 8, 6, 87.5),
        ] {
            let cfg = ExpectiBeamConfig {
                beam_width: bw,
                max_per_root: mpr,
                max_det_depth: 6,
                max_boundaries_per_root: mbpr,
                root_max_actions: 16,
                post_plies: 1,
                post_width: pw,
                crn_worlds: 9,
                step_cost_cp: step_cp,
                steady_g4: true,
                use_endgame_solver: true,
                full_mlp_prefix: true,
                fixed_horizon: Some(7),
                spatial_model: Some(sm.clone()),
                ..Default::default()
            };
            let (out, wall_s) = run_parallel(&seeds, |s| {
                let t0 = Instant::now();
                let mut game_cfg = BSConfig::default();
                game_cfg.garbage.total_lines = Some(100);
                game_cfg.prng_seed = Some(s);
                let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
                let mut searcher = ExpectiBeamSearcher::new_srs();
                let mut bag_tracker = BagTracker::new();
                let mut res = GameRes { seed: s, ..Default::default() };
                let mut hist = [0usize; 10];
                let mut b_d_sum = 0.0f64;
                let mut b_d_cnt = 0usize;
                while res.ds_total < 100 && stacker.current_piece_type().is_some() && res.pieces < 400 {
                    let snap = stacker.snapshot().unwrap();
                    let g_rows = garbage_rows(&stacker);
                    let rem_g = 100usize.saturating_sub(res.ds_total) as u16;
                    let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
                    let ctx = GameContext {
                        garbage_rows: Some(g_rows),
                        remaining_garbage: Some(rem_g),
                        next_bag_mask: Some(bag_mask),
                    };
                    let r = searcher.search_with_ctx(&snap, ctx, &cfg);
                    if r.inputs.is_empty() { break; }
                    if r.used_endgame_solver {
                        res.eg_moves += 1;
                    } else {
                        b_d_sum += r.avg_boundary_depth;
                        b_d_cnt += 1;
                        for d in 0..10 { hist[d] += r.leaf_depth_hist[d]; }
                    }
                    let mut inp = r.inputs;
                    assert_eq!(inp.pop(), Some(Input::HD));
                    stacker.run(inp);
                    let (lines, ds) = stacker.hard_drop();
                    res.pieces += 1;
                    res.ds_total += ds;
                    res.nds += lines.saturating_sub(ds);
                    if ds > 0 && h1_blocks_over(&stacker) > 0 { res.cov_nxt += 1; }
                }
                res.topout = res.ds_total < 100;
                res.avg_depth = if b_d_cnt > 0 { b_d_sum / b_d_cnt as f64 } else { 0.0 };
                res.elapsed_s = t0.elapsed().as_secs_f64();
                (res, hist)
            });
            let res: Vec<GameRes> = out.iter().map(|x| x.0.clone()).collect();
            let mut tot_h = [0usize; 10];
            for (_, h) in &out {
                for d in 0..10 { tot_h[d] += h[d]; }
            }
            let tot_leaves: usize = tot_h.iter().sum();
            let mean_leaf_d = if tot_leaves > 0 {
                tot_h.iter().enumerate().map(|(d, &c)| (d * c) as f64).sum::<f64>() / tot_leaves as f64
            } else { 0.0 };
            summarize(name, &res, wall_s, Some(&ref_res));
            println!(
                "  leaf_depth (n={}, mean={:.2}): d1={:.1}% d2={:.1}% d3={:.1}% d4={:.1}% d5={:.1}% d6={:.1}% d7={:.1}%",
                tot_leaves,
                mean_leaf_d,
                100.0 * tot_h[1] as f64 / tot_leaves.max(1) as f64,
                100.0 * tot_h[2] as f64 / tot_leaves.max(1) as f64,
                100.0 * tot_h[3] as f64 / tot_leaves.max(1) as f64,
                100.0 * tot_h[4] as f64 / tot_leaves.max(1) as f64,
                100.0 * tot_h[5] as f64 / tot_leaves.max(1) as f64,
                100.0 * tot_h[6] as f64 / tot_leaves.max(1) as f64,
                100.0 * tot_h[7] as f64 / tot_leaves.max(1) as f64,
            );
        }
        return;
    }

    if mode == "expecti20" {
        let mut ref_cfg = base_m.clone();
        ref_cfg.simulations = 2400;
        ref_cfg.steady_g4 = true;
        ref_cfg.use_endgame_solver = true;
        ref_cfg.use_transposition = true;
        ref_cfg.dag_propagate_parents = true;
        ref_cfg.cpw_alpha = 0.0;
        let (ref_res, ref_wall) = run_parallel(&seeds, |s| play_ismcts_seed(s, &ref_cfg));
        summarize("G4Approx_ISMCTS_s2400", &ref_res, ref_wall, None);

        for &(name, bw, mpr, mbpr, pw, step_cp) in &[
            ("EB_G4_d6_H7_b64_m4_s87.5", 64usize, 10usize, 4usize, 4usize, 87.5f64),
            ("EB_G4_d6_H7_b96_m8_pw6_s87.5", 96, 12, 8, 6, 87.5),
        ] {
            let cfg = ExpectiBeamConfig {
                beam_width: bw,
                max_per_root: mpr,
                max_det_depth: 6,
                max_boundaries_per_root: mbpr,
                root_max_actions: 16,
                post_plies: 1,
                post_width: pw,
                crn_worlds: 9,
                step_cost_cp: step_cp,
                steady_g4: true,
                use_endgame_solver: true,
                full_mlp_prefix: true,
                fixed_horizon: Some(7),
                spatial_model: Some(sm.clone()),
                ..Default::default()
            };
            let (res, wall_s) = run_parallel(&seeds, |s| play_expecti_seed(s, &cfg));
            summarize(name, &res, wall_s, Some(&ref_res));
        }
        return;
    }

    if mode == "fullmlp_anchor" {
        let mut b_cfg = BeamConfig::default();
        b_cfg.spatial_model = Some(sm.clone());
        b_cfg.rollout_top_k = 0;
        b_cfg.beam_width = 80;
        b_cfg.max_per_root = 16;
        b_cfg.bag_det_extend = true;
        b_cfg.endgame_solver = true;
        b_cfg.simulate_cheese_spawn = true;
        b_cfg.spatial_rerank_only = false;
        b_cfg.spatial_no_pe_internal = false;
        b_cfg.root_pimc_prescreen_worlds = 0;
        b_cfg.root_pimc_roots = 32;
        b_cfg.root_pimc_fine_roots = 10;
        b_cfg.root_pimc_worlds = 16;
        b_cfg.root_pimc_horizon = 8;
        b_cfg.root_pimc_width = 28;
        b_cfg.root_pimc_margin = 500;
        b_cfg.root_pimc_weight_pct = 100;
        b_cfg.root_pimc_steady_g4 = false;
        b_cfg.root_pimc_cvar_pct = 25;
        let (f_res, f_wall) = run_parallel(&seeds, |s| {
            let r = play_beam_seed(s, &b_cfg);
            eprintln!("  [fullmlp_w16] seed={} pieces={} top={} nds={} cov={} t={:.1}s",
                r.seed, r.pieces, r.topout, r.nds, r.cov_nxt, r.elapsed_s);
            r
        });
        summarize("fullmlp_w16_h8_b28_cvar25", &f_res, f_wall, None);
        return;
    }

    if mode == "clean_chain_diag" {
        // Direction C diagnostic v2 (True G9 shifted-height physics, full FastPlace equality,
        // separates feasible / step1-match / actually-executed, and compares Fork-Step1 vs Fork-FullSeq):
        let mut main_cfg = base_m.clone();
        main_cfg.simulations = 2400;
        main_cfg.steady_g4 = true;
        main_cfg.use_endgame_solver = true;
        main_cfg.use_transposition = true;
        main_cfg.dag_propagate_parents = true;
        main_cfg.cpw_alpha = 0.0;

        let mut fork_cfg = main_cfg.clone();
        fork_cfg.simulations = 600;

        #[inline]
        fn fp_eq(a: FastPlace, b: FastPlace) -> bool {
            a.color_idx == b.color_idx
                && a.did_hold == b.did_hold
                && a.tf == b.tf
                && a.norm_i == b.norm_i
                && a.norm_j == b.norm_j
        }

        fn fb_cov_nxt(b: &FastBoard) -> usize {
            if b.garbage_rows == 0 || b.rows == 0 {
                return 0;
            }
            let top_g = (b.garbage_rows as usize) - 1;
            if top_g >= b.rows as usize {
                return 0;
            }
            let row = b.data[top_g];
            let hole = match (0..10u16).find(|&c| (row & (1u16 << c)) == 0) {
                Some(h) => h,
                None => return 0,
            };
            let mut bo = 0usize;
            for r in (top_g + 1)..(b.rows as usize) {
                if (b.data[r] & (1u16 << hole)) != 0 {
                    bo += 1;
                }
            }
            bo
        }

        fn shift_vis6(vq: &[u8; 6], vl: usize, consumed: usize) -> ([u8; 6], usize) {
            let kept = vl.saturating_sub(consumed);
            let mut out = [0u8; 6];
            for i in 0..kept {
                out[i] = vq[consumed + i];
            }
            (out, kept)
        }

        /// Apply true Jstris G9 garbage refill height shift WITHOUT peeking future holes.
        /// Returns None if the shifted board tops out (`rows + n_spawn >= 20`).
        fn apply_g9_height_shift(b: &mut FastBoard, lines: u8, rem: u16) -> Option<usize> {
            let target_g = if lines > 0 { 4usize } else { 9usize };
            let g_after = b.garbage_rows as usize;
            let unsp = (rem as usize).saturating_sub(g_after);
            let n_spawn = if rem > 0 {
                target_g.saturating_sub(g_after).min(unsp)
            } else {
                0
            };
            if n_spawn == 0 {
                return Some(0);
            }
            if (b.rows as usize) + n_spawn >= 20 {
                return None;
            }
            let old_r = b.rows as usize;
            for rr in (0..old_r).rev() {
                b.data[rr + n_spawn] = b.data[rr];
            }
            // Opaque sentinel rows below original visible garbage (unspawned rows are never counted in ds!)
            for rr in 0..n_spawn {
                b.data[rr] = 0xFDFF;
            }
            b.rows = (old_r + n_spawn) as u8;
            b.garbage_rows = (g_after + n_spawn) as u8;
            Some(n_spawn)
        }

        #[derive(Clone, Copy)]
        struct ChainCand {
            seq: [Option<FastPlace>; 3],
            seq_len: usize,
            clean_ds: usize,
            end_v: f64,
        }

        fn detect_clean_chains_g9(
            fst: &FastShapeTable,
            pgen: &mut FastPlaceGen,
            sm: &SpatialValueModel,
            board0: &FastBoard,
            hold0: Option<u8>,
            rem_g0: u16,
            vis_q0: &[u8; 6],
            vis_len0: usize,
            bag_mask: u8,
        ) -> Vec<ChainCand> {
            let max_vis_g = board0.garbage_rows as usize;
            if max_vis_g < 2 || vis_len0 == 0 {
                return Vec::new();
            }
            let cur0 = Some(vis_q0[0]);
            let (c_nh0, c_h0) = if hold0.is_some() {
                (cur0, hold0)
            } else {
                (cur0, if vis_len0 > 1 { Some(vis_q0[1]) } else { None })
            };
            let mut root_places = Vec::with_capacity(128);
            pgen.generate_for_state(fst, board0, c_nh0, c_h0, &mut root_places);

            let mut best_for_root: Vec<ChainCand> = Vec::new();
            let mut tmp1 = Vec::with_capacity(128);
            let mut tmp2 = Vec::with_capacity(128);

            for &fp0 in &root_places {
                let mut b1 = *board0;
                let o0 = &fst.shapes[fp0.color_idx as usize].orients[fp0.tf.2 as usize];
                let (l1, ds1, _) = b1.place_and_sift(o0, fp0.norm_i, fp0.norm_j);
                if b1.rows >= 20 {
                    continue;
                }
                let ds1_c = (ds1 as usize).min(max_vis_g);
                let orig_rem1 = max_vis_g.saturating_sub(ds1_c);
                let rem1 = rem_g0.saturating_sub(ds1_c as u16);
                if apply_g9_height_shift(&mut b1, l1, rem1).is_none() {
                    continue;
                }
                let (h1, cons1) = if hold0.is_some() {
                    if fp0.did_hold { (cur0, 1) } else { (hold0, 1) }
                } else if fp0.did_hold {
                    (cur0, 2)
                } else {
                    (None, 1)
                };
                let (vq1, vl1) = shift_vis6(vis_q0, vis_len0, cons1);

                let mut best_cand: Option<ChainCand> = None;
                if ds1_c >= 2 && (orig_rem1 == 0 || fb_cov_nxt(&b1) == 0) && b1.rows <= 16 {
                    let v = IsMctsSearcher::eval_board_v_bc4(sm, &b1, rem1, h1, &vq1[..vl1], bag_mask) + 100.0;
                    best_cand = Some(ChainCand {
                        seq: [Some(fp0), None, None],
                        seq_len: 1,
                        clean_ds: ds1_c,
                        end_v: v,
                    });
                }

                // Ply 2 (true G9 post-spawn height, visible pieces only)
                let mn1 = if h1.is_some() { 1 } else { 2 };
                if vl1 >= mn1 && orig_rem1 > 0 {
                    let cur1 = Some(vq1[0]);
                    let (c_nh1, c_h1) = if h1.is_some() { (cur1, h1) } else { (cur1, Some(vq1[1])) };
                    pgen.generate_for_state(fst, &b1, c_nh1, c_h1, &mut tmp1);
                    let mut p2_states: Vec<(i32, FastBoard, Option<u8>, u16, [u8; 6], usize, usize, usize, FastPlace)> = Vec::new();
                    for &fp1 in &tmp1 {
                        let mut b2 = b1;
                        let o1 = &fst.shapes[fp1.color_idx as usize].orients[fp1.tf.2 as usize];
                        let (l2, ds2, _) = b2.place_and_sift(o1, fp1.norm_i, fp1.norm_j);
                        if b2.rows >= 20 {
                            continue;
                        }
                        let ds2_c = (ds2 as usize).min(orig_rem1);
                        let tot_ds2 = ds1_c + ds2_c;
                        let orig_rem2 = orig_rem1.saturating_sub(ds2_c);
                        let rem2 = rem_g0.saturating_sub(tot_ds2 as u16);
                        if apply_g9_height_shift(&mut b2, l2, rem2).is_none() {
                            continue;
                        }
                        let (h2, cons2) = if h1.is_some() {
                            if fp1.did_hold { (cur1, 1) } else { (h1, 1) }
                        } else if fp1.did_hold {
                            (cur1, 2)
                        } else {
                            (None, 1)
                        };
                        let (vq2, vl2) = shift_vis6(&vq1, vl1, cons2);
                        let cov2 = if orig_rem2 == 0 { 0 } else { fb_cov_nxt(&b2) };
                        if tot_ds2 >= 2 && cov2 == 0 && b2.rows <= 16 {
                            let v = IsMctsSearcher::eval_board_v_bc4(sm, &b2, rem2, h2, &vq2[..vl2], bag_mask) + 200.0;
                            let better = match best_cand {
                                None => true,
                                Some(bc) => tot_ds2 > bc.clean_ds || (tot_ds2 == bc.clean_ds && v < bc.end_v),
                            };
                            if better {
                                best_cand = Some(ChainCand {
                                    seq: [Some(fp0), Some(fp1), None],
                                    seq_len: 2,
                                    clean_ds: tot_ds2,
                                    end_v: v,
                                });
                            }
                        }
                        let pri = -(tot_ds2 as i32) * 20 + (cov2 as i32) * 8 + (b2.rows as i32) * 2;
                        p2_states.push((pri, b2, h2, rem2, vq2, vl2, tot_ds2, orig_rem2, fp1));
                    }
                    p2_states.sort_by_key(|x| x.0);
                    p2_states.truncate(8);

                    // Ply 3 (true G9 post-spawn height, visible pieces only)
                    for &(_, b2, h2, _rem2, vq2, vl2, tot_ds2, orig_rem2, fp1) in &p2_states {
                        let mn2 = if h2.is_some() { 1 } else { 2 };
                        if vl2 < mn2 || orig_rem2 == 0 {
                            continue;
                        }
                        let cur2 = Some(vq2[0]);
                        let (c_nh2, c_h2) = if h2.is_some() { (cur2, h2) } else { (cur2, Some(vq2[1])) };
                        pgen.generate_for_state(fst, &b2, c_nh2, c_h2, &mut tmp2);
                        for &fp2 in &tmp2 {
                            let mut b3 = b2;
                            let o2 = &fst.shapes[fp2.color_idx as usize].orients[fp2.tf.2 as usize];
                            let (l3, ds3, _) = b3.place_and_sift(o2, fp2.norm_i, fp2.norm_j);
                            if b3.rows >= 20 {
                                continue;
                            }
                            let ds3_c = (ds3 as usize).min(orig_rem2);
                            let tot_ds3 = tot_ds2 + ds3_c;
                            let orig_rem3 = orig_rem2.saturating_sub(ds3_c);
                            let rem3 = rem_g0.saturating_sub(tot_ds3 as u16);
                            if apply_g9_height_shift(&mut b3, l3, rem3).is_none() {
                                continue;
                            }
                            if tot_ds3 >= 2 && (orig_rem3 == 0 || fb_cov_nxt(&b3) == 0) && b3.rows <= 16 {
                                let (h3, cons3) = if h2.is_some() {
                                    if fp2.did_hold { (cur2, 1) } else { (h2, 1) }
                                } else if fp2.did_hold {
                                    (cur2, 2)
                                } else {
                                    (None, 1)
                                };
                                let (vq3, vl3) = shift_vis6(&vq2, vl2, cons3);
                                let v = IsMctsSearcher::eval_board_v_bc4(sm, &b3, rem3, h3, &vq3[..vl3], bag_mask) + 300.0;
                                let better = match best_cand {
                                    None => true,
                                    Some(bc) => tot_ds3 > bc.clean_ds || (tot_ds3 == bc.clean_ds && v < bc.end_v),
                                };
                                if better {
                                    best_cand = Some(ChainCand {
                                        seq: [Some(fp0), Some(fp1), Some(fp2)],
                                        seq_len: 3,
                                        clean_ds: tot_ds3,
                                        end_v: v,
                                    });
                                }
                            }
                        }
                    }
                }

                if let Some(bc) = best_cand {
                    best_for_root.push(bc);
                }
            }
            best_for_root
        }

        fn finish_fork_seq(
            mut stacker: Stacker,
            mut bag_tracker: BagTracker,
            mut ds_total: usize,
            forced_fps: &[FastPlace],
            fallback_first_inputs: Option<Vec<Input>>,
            fst: &FastShapeTable,
            cfg: &IsMctsConfig,
        ) -> (usize, bool, bool) {
            let mut searcher = IsMctsSearcher::new_srs();
            let mut eb_fin = ExpectiBeamSearcher::new_srs();
            let mut pgen = FastPlaceGen::new();
            let mut tmp = Vec::with_capacity(128);
            let mut pieces = 0usize;
            let mut all_forced_valid = true;

            if let Some(in0) = fallback_first_inputs {
                let mut inp = in0;
                assert_eq!(inp.pop(), Some(Input::HD));
                stacker.run(inp);
                let (_l, ds0) = stacker.hard_drop();
                pieces += 1;
                ds_total += ds0;
            } else {
                for (step_k, &fp) in forced_fps.iter().enumerate() {
                    if ds_total >= 100 || stacker.current_piece_type().is_none() {
                        break;
                    }
                    let snap = stacker.snapshot().unwrap();
                    let g_rows = garbage_rows(&stacker);
                    let _ = bag_tracker.observe(snap.hold, &snap.queue);
                    if step_k > 0 {
                        // Verify placement is still legal on real post-spawn Stacker board!
                        let fb = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
                        let hold = snap.hold.map(|c| color_to_idx(c) as u8);
                        let cur = snap.queue.first().map(|&c| color_to_idx(c) as u8);
                        let (c_nh, c_h) = if hold.is_some() {
                            (cur, hold)
                        } else {
                            (cur, snap.queue.get(1).map(|&c| color_to_idx(c) as u8))
                        };
                        pgen.generate_for_state(fst, &fb, c_nh, c_h, &mut tmp);
                        if !tmp.iter().any(|&p| fp_eq(p, fp)) {
                            all_forced_valid = false;
                            break;
                        }
                    }
                    let mut inp = eb_fin.fp_to_inputs(&snap.matrix, fp);
                    if inp.pop() != Some(Input::HD) {
                        all_forced_valid = false;
                        break;
                    }
                    stacker.run(inp);
                    let (_l, ds) = stacker.hard_drop();
                    pieces += 1;
                    ds_total += ds;
                }
            }

            while ds_total < 100 && stacker.current_piece_type().is_some() && pieces < 350 {
                let snap = stacker.snapshot().unwrap();
                let g_rows = garbage_rows(&stacker);
                let rem_g = 100usize.saturating_sub(ds_total) as u16;
                let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
                let ctx = GameContext {
                    garbage_rows: Some(g_rows),
                    remaining_garbage: Some(rem_g),
                    next_bag_mask: Some(bag_mask),
                };
                let r = searcher.search_with_ctx(&snap, ctx, cfg);
                if r.inputs.is_empty() {
                    break;
                }
                let mut inp = r.inputs;
                assert_eq!(inp.pop(), Some(Input::HD));
                stacker.run(inp);
                let (_l, ds) = stacker.hard_drop();
                pieces += 1;
                ds_total += ds;
            }
            (pieces, ds_total < 100, all_forced_valid)
        }

        let t0 = Instant::now();
        let fst = FastShapeTable::new_srs();
        let mut pgen = FastPlaceGen::new();

        let mut mid_states = 0usize;
        let mut avail_ds2 = 0usize;
        let mut step1_match_ds2 = 0usize;
        let mut actual_exec_ds2 = 0usize;
        let mut avail_ds3 = 0usize;
        let mut step1_match_ds3 = 0usize;
        let mut actual_exec_ds3 = 0usize;

        let mut d_step1_ds2: Vec<f64> = Vec::new();
        let mut d_full_ds2: Vec<f64> = Vec::new();
        let mut d_step1_ds3: Vec<f64> = Vec::new();
        let mut d_full_ds3: Vec<f64> = Vec::new();
        let mut full_seq_total = 0usize;
        let mut full_seq_valid = 0usize;
        let mut top_s1 = 0usize;
        let mut top_full = 0usize;
        let mut top_mcts = 0usize;

        for &seed in &seeds {
            let mut game_cfg = BSConfig::default();
            game_cfg.garbage.total_lines = Some(100);
            game_cfg.prng_seed = Some(seed);
            let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
            let mut searcher = IsMctsSearcher::new_srs();
            let mut bag_tracker = BagTracker::new();
            let mut ds_total = 0usize;
            let mut pieces = 0usize;
            let mut forks_this_seed = 0usize;

            // Record per-ply (avail_max_ds, step1_matched_ds, real_ds_this_ply, real_cov_after)
            let mut traj: Vec<(usize, usize, usize, usize)> = Vec::new();

            while ds_total < 100 && stacker.current_piece_type().is_some() && pieces < 400 {
                let snap = stacker.snapshot().unwrap();
                let g_rows = garbage_rows(&stacker);
                let rem_g = 100usize.saturating_sub(ds_total) as u16;
                let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
                let ctx = GameContext {
                    garbage_rows: Some(g_rows),
                    remaining_garbage: Some(rem_g),
                    next_bag_mask: Some(bag_mask),
                };
                let r = searcher.search_with_ctx(&snap, ctx, &main_cfg);
                if r.inputs.is_empty() {
                    break;
                }

                let mut avail_max = 0usize;
                let mut matched_ds = 0usize;

                if rem_g > 15 && g_rows >= 2 {
                    mid_states += 1;
                    let fb = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
                    let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
                    let mut vq0 = [0u8; 6];
                    let vl0 = snap.queue.len().min(6);
                    for i in 0..vl0 {
                        vq0[i] = color_to_idx(snap.queue[i]) as u8;
                    }
                    let chains = detect_clean_chains_g9(&fst, &mut pgen, &sm, &fb, hold0, rem_g, &vq0, vl0, bag_mask);
                    if !chains.is_empty() {
                        avail_max = chains.iter().map(|c| c.clean_ds).max().unwrap_or(0);
                        avail_ds2 += 1;
                        if avail_max >= 3 {
                            avail_ds3 += 1;
                        }
                        if let Some(cfp) = r.best_place {
                            matched_ds = chains
                                .iter()
                                .filter(|c| c.seq[0].map_or(false, |fp0| fp_eq(fp0, cfp)))
                                .map(|c| c.clean_ds)
                                .max()
                                .unwrap_or(0);
                        }
                        if matched_ds >= 2 {
                            step1_match_ds2 += 1;
                        }
                        if avail_max >= 3 && matched_ds >= 3 {
                            step1_match_ds3 += 1;
                        }
                        let missed2 = matched_ds < 2;
                        let missed3 = avail_max >= 3 && matched_ds < 3;
                        if (missed2 || missed3) && forks_this_seed < 6 {
                            forks_this_seed += 1;
                            let best_c = chains
                                .iter()
                                .max_by(|a, b| a.clean_ds.cmp(&b.clean_ds).then_with(|| b.end_v.total_cmp(&a.end_v)))
                                .unwrap();
                            let forced_all: Vec<FastPlace> = best_c.seq[..best_c.seq_len]
                                .iter()
                                .filter_map(|x| *x)
                                .collect();
                            let (p_mcts, tm, _) = finish_fork_seq(
                                stacker.clone(),
                                bag_tracker.clone(),
                                ds_total,
                                &[],
                                Some(r.inputs.clone()),
                                &fst,
                                &fork_cfg,
                            );
                            let (p_s1, ts1, _) = finish_fork_seq(
                                stacker.clone(),
                                bag_tracker.clone(),
                                ds_total,
                                &forced_all[..1],
                                None,
                                &fst,
                                &fork_cfg,
                            );
                            let (p_full, tfull, valid_full) = finish_fork_seq(
                                stacker.clone(),
                                bag_tracker.clone(),
                                ds_total,
                                &forced_all,
                                None,
                                &fst,
                                &fork_cfg,
                            );
                            full_seq_total += 1;
                            if valid_full {
                                full_seq_valid += 1;
                            }
                            if tm { top_mcts += 1; }
                            if ts1 { top_s1 += 1; }
                            if tfull { top_full += 1; }
                            if !tm && !ts1 && !tfull {
                                let ds1_v = (p_s1 as f64) - (p_mcts as f64);
                                let dfull_v = (p_full as f64) - (p_mcts as f64);
                                if missed2 {
                                    d_step1_ds2.push(ds1_v);
                                    d_full_ds2.push(dfull_v);
                                }
                                if missed3 {
                                    d_step1_ds3.push(ds1_v);
                                    d_full_ds3.push(dfull_v);
                                }
                            }
                        }
                    }
                }

                let mut inp = r.inputs;
                assert_eq!(inp.pop(), Some(Input::HD));
                stacker.run(inp);
                let (_l, ds) = stacker.hard_drop();
                let cov_after = h1_blocks_over(&stacker);
                traj.push((avail_max, matched_ds, ds, cov_after));
                pieces += 1;
                ds_total += ds;
            }

            // Evaluate actual execution over next 1..3 real plies in Stacker
            for t in 0..traj.len() {
                let av = traj[t].0;
                if av < 2 { continue; }
                let mut cum_ds = 0usize;
                let mut exec2 = false;
                let mut exec3 = false;
                for k in 0..3 {
                    if t + k >= traj.len() { break; }
                    cum_ds += traj[t + k].2;
                    if traj[t + k].3 == 0 {
                        if cum_ds >= 2 { exec2 = true; }
                        if cum_ds >= 3 { exec3 = true; }
                    }
                }
                if exec2 { actual_exec_ds2 += 1; }
                if av >= 3 && exec3 { actual_exec_ds3 += 1; }
            }
        }

        let mean_se = |xs: &[f64]| -> (f64, f64) {
            if xs.is_empty() { return (f64::NAN, f64::NAN); }
            let m = xs.iter().sum::<f64>() / xs.len() as f64;
            let var = if xs.len() > 1 {
                xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
            } else { 0.0 };
            (m, (var / xs.len() as f64).sqrt())
        };
        let (ms1_2, ses1_2) = mean_se(&d_step1_ds2);
        let (mf_2, sef_2) = mean_se(&d_full_ds2);
        let (ms1_3, ses1_3) = mean_se(&d_step1_ds3);
        let (mf_3, sef_3) = mean_se(&d_full_ds3);
        println!(
            "CLEAN_CHAIN_DIAG_V2 (G9-shifted, full FastPlace eq, seeds={}, wall={:.1}s, mid_states={}):\n  \
             ds>=2: avail={}/{} ({:.1}%) | step1_match={}/{} ({:.1}%) | actual_exec={}/{} ({:.1}%)\n    \
             missed_fork(n={}): Fork-Step1={:+.2}±{:.2} pc | Fork-FullSeq={:+.2}±{:.2} pc\n  \
             ds>=3: avail={}/{} ({:.1}%) | step1_match={}/{} ({:.1}%) | actual_exec={}/{} ({:.1}%)\n    \
             missed_fork(n={}): Fork-Step1={:+.2}±{:.2} pc | Fork-FullSeq={:+.2}±{:.2} pc\n  \
             full_seq_legal_on_real_G9={}/{} ({:.1}%) | fork_topouts: mcts={} step1={} full={}",
            seeds.len(),
            t0.elapsed().as_secs_f64(),
            mid_states,
            avail_ds2, mid_states, 100.0 * avail_ds2 as f64 / mid_states.max(1) as f64,
            step1_match_ds2, avail_ds2, 100.0 * step1_match_ds2 as f64 / avail_ds2.max(1) as f64,
            actual_exec_ds2, avail_ds2, 100.0 * actual_exec_ds2 as f64 / avail_ds2.max(1) as f64,
            d_step1_ds2.len(), ms1_2, ses1_2, mf_2, sef_2,
            avail_ds3, mid_states, 100.0 * avail_ds3 as f64 / mid_states.max(1) as f64,
            step1_match_ds3, avail_ds3, 100.0 * step1_match_ds3 as f64 / avail_ds3.max(1) as f64,
            actual_exec_ds3, avail_ds3, 100.0 * actual_exec_ds3 as f64 / avail_ds3.max(1) as f64,
            d_step1_ds3.len(), ms1_3, ses1_3, mf_3, sef_3,
            full_seq_valid, full_seq_total, 100.0 * full_seq_valid as f64 / full_seq_total.max(1) as f64,
            top_mcts, top_s1, top_full,
        );
        return;
    }

    if mode == "next5_gap_diag" {
        // Direction A pre-test v2 (on training seeds, e.g. 10001..=10010):
        // 1. Strict 7-bag counterfactual generator + full-history 7-bag validator + exact bag_mask equality.
        // 2. True paired CRN via `external_base_seed` (no root_q hashing!) vs same-queue different-seed noise control.
        // 3. Separates: (a) sampling noise, (b) ordering effect on best_q, (c) fixed-candidate paired Q & regret,
        //    and (d) REAL G9 Stacker continuation piece-count cost when playing perm_k's move on real perm_0!
        let mut gen_cfg = base_m.clone();
        gen_cfg.simulations = 600;
        gen_cfg.steady_g4 = true;
        gen_cfg.use_endgame_solver = true;
        gen_cfg.use_transposition = true;
        gen_cfg.dag_propagate_parents = true;
        gen_cfg.cpw_alpha = 0.0;

        let mut teacher_cfg = gen_cfg.clone();
        teacher_cfg.simulations = 1200;

        let mut fork_cfg = gen_cfg.clone();
        fork_cfg.simulations = 600;

        #[inline]
        fn fp_eq5(a: FastPlace, b: FastPlace) -> bool {
            a.color_idx == b.color_idx
                && a.did_hold == b.did_hold
                && a.tf == b.tf
                && a.norm_i == b.norm_i
                && a.norm_j == b.norm_j
        }

        fn verify_7bag_stream(stream: &[u8]) -> bool {
            for chunk in stream.chunks(7) {
                let mut m = 0u8;
                for &p in chunk {
                    if p >= 7 || (m & (1u8 << p)) != 0 {
                        return false;
                    }
                    m |= 1u8 << p;
                }
            }
            true
        }

        /// Generate up to 6 distinct 7-bag-legal permutations of `next5` given the split index `k1`
        /// (first `k1` pieces belong to current bag, remaining `5 - k1` pieces belong to next bag).
        fn gen_7bag_perms(k1: usize) -> Vec<[usize; 5]> {
            fn all_perms(n: usize) -> Vec<Vec<usize>> {
                if n == 0 {
                    return vec![vec![]];
                }
                let mut res = vec![vec![]];
                for i in 0..n {
                    let mut next = Vec::new();
                    for p in &res {
                        for pos in 0..=p.len() {
                            let mut np = p.clone();
                            np.insert(pos, i);
                            next.push(np);
                        }
                    }
                    res = next;
                }
                res
            }
            let p1 = all_perms(k1);
            let p2 = all_perms(5 - k1);
            let mut all = Vec::new();
            for a in &p1 {
                for b in &p2 {
                    let mut arr = [0usize; 5];
                    for i in 0..k1 {
                        arr[i] = a[i];
                    }
                    for j in 0..(5 - k1) {
                        arr[k1 + j] = k1 + b[j];
                    }
                    all.push(arr);
                }
            }
            // Ensure identity [0,1,2,3,4] is first, then pick 5 maximally spread distinct perms
            all.sort();
            let mut out = vec![[0, 1, 2, 3, 4]];
            if all.len() >= 6 {
                let step = (all.len() - 1) / 5;
                for i in 1..=5 {
                    let idx = (i * step).min(all.len() - 1);
                    if !out.contains(&all[idx]) {
                        out.push(all[idx]);
                    }
                }
                for cand in &all {
                    if out.len() >= 6 {
                        break;
                    }
                    if !out.contains(cand) {
                        out.push(*cand);
                    }
                }
            }
            out
        }

        fn finish_real_g9(
            mut stacker: Stacker,
            mut bag_tracker: BagTracker,
            mut ds_total: usize,
            first_inputs: Vec<Input>,
            cfg: &IsMctsConfig,
        ) -> (usize, bool) {
            let mut searcher = IsMctsSearcher::new_srs();
            let mut pieces = 0usize;
            let mut inp0 = first_inputs;
            assert_eq!(inp0.pop(), Some(Input::HD));
            stacker.run(inp0);
            let (_l, ds0) = stacker.hard_drop();
            pieces += 1;
            ds_total += ds0;

            while ds_total < 100 && stacker.current_piece_type().is_some() && pieces < 350 {
                let snap = stacker.snapshot().unwrap();
                let g_rows = garbage_rows(&stacker);
                let rem_g = 100usize.saturating_sub(ds_total) as u16;
                let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
                let ctx = GameContext {
                    garbage_rows: Some(g_rows),
                    remaining_garbage: Some(rem_g),
                    next_bag_mask: Some(bag_mask),
                };
                let r = searcher.search_with_ctx(&snap, ctx, cfg);
                if r.inputs.is_empty() {
                    break;
                }
                let mut inp = r.inputs;
                assert_eq!(inp.pop(), Some(Input::HD));
                stacker.run(inp);
                let (_l, ds) = stacker.hard_drop();
                pieces += 1;
                ds_total += ds;
            }
            (pieces, ds_total < 100)
        }

        let t0 = Instant::now();
        // Store: (snap, ctx, stacker_clone, bag_tracker_clone, ds_total, stream_prefix_before_next1, k1_split)
        let mut states = Vec::new();
        for &seed in &seeds {
            let mut game_cfg = BSConfig::default();
            game_cfg.garbage.total_lines = Some(100);
            game_cfg.prng_seed = Some(seed);
            let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
            let mut searcher = IsMctsSearcher::new_srs();
            let mut bag_tracker = BagTracker::new();
            let mut ds_total = 0usize;
            let mut ply = 0usize;

            // Track exact piece stream from ply 0 (initially queue[0..6])
            let mut stream: Vec<u8> = Vec::with_capacity(512);
            let mut idx_cur = 0usize;

            while ds_total < 100 && stacker.current_piece_type().is_some() && ply < 300 {
                let snap = stacker.snapshot().unwrap();
                if stream.is_empty() {
                    for &c in &snap.queue {
                        stream.push(color_to_idx(c) as u8);
                    }
                } else {
                    // Advance stream tail to cover current snap.queue[0..len]
                    let target_len = idx_cur + snap.queue.len();
                    while stream.len() < target_len {
                        let q_pos = stream.len() - idx_cur;
                        stream.push(color_to_idx(snap.queue[q_pos]) as u8);
                    }
                }
                assert!(verify_7bag_stream(&stream), "true Stacker stream violated 7-bag!");

                let g_rows = garbage_rows(&stacker);
                let rem_g = 100usize.saturating_sub(ds_total) as u16;
                let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
                let ctx = GameContext {
                    garbage_rows: Some(g_rows),
                    remaining_garbage: Some(rem_g),
                    next_bag_mask: Some(bag_mask),
                };

                let idx_next1 = idx_cur + 1;
                let r_bag = idx_next1 % 7;
                let k1 = (7 - r_bag).min(5);
                // Require >= 6 distinct 7-bag-legal permutations (true whenever k1 >= 3 or (k1 == 2 && 5-k1 == 3))
                let perms_avail = (k1 >= 3) || (k1 == 2);

                if ply >= 12
                    && ply % 14 == 0
                    && rem_g > 15
                    && snap.hold.is_some()
                    && snap.queue.len() == 6
                    && perms_avail
                {
                    let mut mask5 = 0u8;
                    for &c in &snap.queue[1..6] {
                        mask5 |= 1u8 << color_to_idx(c);
                    }
                    if mask5.count_ones() >= 4 {
                        states.push((
                            snap.clone(),
                            ctx,
                            stacker.clone(),
                            bag_tracker.clone(),
                            ds_total,
                            stream[..idx_next1].to_vec(),
                            k1,
                        ));
                        if states.len() >= 50 {
                            break;
                        }
                    }
                }

                let r = searcher.search_with_ctx(&snap, ctx, &gen_cfg);
                if r.inputs.is_empty() {
                    break;
                }
                let had_hold = snap.hold.is_some();
                let did_hold = r.inputs.first() == Some(&Input::Hold);
                let consumed = if !had_hold && did_hold { 2 } else { 1 };
                idx_cur += consumed;

                let mut inp = r.inputs;
                assert_eq!(inp.pop(), Some(Input::HD));
                stacker.run(inp);
                let (_l, ds) = stacker.hard_drop();
                ds_total += ds;
                ply += 1;
            }
            if states.len() >= 50 {
                break;
            }
        }

        let mut bc4_max_alias_diff = 0.0f64;
        let mut verified_7bag_total = 0usize;
        let mut verified_7bag_ok = 0usize;

        // Sampling noise control (same queue, 6 different external seeds)
        let mut noise_ranges: Vec<f64> = Vec::new();
        let mut noise_sds: Vec<f64> = Vec::new();
        let mut noise_fixed_sds: Vec<f64> = Vec::new();
        let mut noise_flips = 0usize;
        let mut noise_pairs = 0usize;

        // True paired-CRN 7-bag-legal ordering effect (fixed external seed, 6 verified 7-bag perms, identical bag_mask)
        let mut perm_ranges: Vec<f64> = Vec::new();
        let mut perm_sds: Vec<f64> = Vec::new();
        let mut perm_fixed_sds: Vec<f64> = Vec::new();
        let mut perm_fixed_ranges: Vec<f64> = Vec::new();
        let mut perm_regrets: Vec<f64> = Vec::new();
        let mut perm_flips = 0usize;
        let mut perm_pairs = 0usize;
        let mut states_with_perm_flip = 0usize;

        // Real G9 Stacker continuation cost on flipped states (play perm_k's best move vs perm_0's best move on REAL perm_0)
        let mut real_g9_deltas: Vec<f64> = Vec::new();
        let mut real_g9_top_a0 = 0usize;
        let mut real_g9_top_ak = 0usize;

        let mut searcher = IsMctsSearcher::new_srs();
        let mut eb_fin = ExpectiBeamSearcher::new_srs();

        for (st_idx, (snap, ctx, st_stacker, st_bag, st_ds, prefix_stream, k1)) in
            states.iter().enumerate()
        {
            let g_rows = ctx.garbage_rows.unwrap_or(0);
            let rem_g = ctx.remaining_garbage.unwrap_or(0);
            let bag_mask = ctx.next_bag_mask.unwrap_or(0x7F);
            let fb = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
            let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
            let base_ext_seed = 0xCAFE_BABE_1234_5678u64
                ^ ((st_idx as u64).wrapping_add(1).wrapping_mul(0x9E3779B97F4A7C15));

            // --- A. Sampling Noise Control: identical perm_0, 6 different external seeds ---
            let mut n_qs = Vec::with_capacity(6);
            let mut n_fps = Vec::with_capacity(6);
            let mut n_cands = Vec::with_capacity(6);
            for s_k in 0..6u64 {
                let mut tcfg = teacher_cfg.clone();
                tcfg.external_base_seed =
                    Some(base_ext_seed ^ s_k.wrapping_mul(0xBF58476D1CE4E5B9));
                let r = searcher.search_with_ctx(snap, *ctx, &tcfg);
                n_qs.push(r.best_q as f64);
                n_fps.push(r.best_place);
                n_cands.push(r.root_candidates);
            }
            let n_min = n_qs.iter().copied().fold(f64::INFINITY, f64::min);
            let n_max = n_qs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let n_mean = n_qs.iter().sum::<f64>() / n_qs.len() as f64;
            let n_sd = (n_qs.iter().map(|&x| (x - n_mean).powi(2)).sum::<f64>()
                / (n_qs.len() - 1) as f64)
                .sqrt();
            noise_ranges.push(n_max - n_min);
            noise_sds.push(n_sd);

            if let Some(a0) = n_fps[0] {
                let mut a0_qs = Vec::new();
                for k in 0..6 {
                    if let Some(&(_, _, q, _)) = n_cands[k].iter().find(|c| fp_eq5(c.0, a0)) {
                        a0_qs.push(q);
                    }
                    if k > 0 {
                        if let Some(fk) = n_fps[k] {
                            noise_pairs += 1;
                            if !fp_eq5(a0, fk) {
                                noise_flips += 1;
                            }
                        }
                    }
                }
                if a0_qs.len() >= 2 {
                    let m = a0_qs.iter().sum::<f64>() / a0_qs.len() as f64;
                    let sd = (a0_qs.iter().map(|&x| (x - m).powi(2)).sum::<f64>()
                        / (a0_qs.len() - 1) as f64)
                        .sqrt();
                    noise_fixed_sds.push(sd);
                }
            }

            // --- B. True Paired-CRN 7-Bag-Legal Permutations (FIXED external_base_seed!) ---
            let perms = gen_7bag_perms(*k1);
            let mut bc4_vals = Vec::with_capacity(perms.len());
            let mut p_qs = Vec::with_capacity(perms.len());
            let mut p_fps = Vec::with_capacity(perms.len());
            let mut p_cands = Vec::with_capacity(perms.len());

            let mut tcfg_crn = teacher_cfg.clone();
            tcfg_crn.external_base_seed = Some(base_ext_seed);

            for perm in &perms {
                let mut psnap = snap.clone();
                let mut cf_stream = prefix_stream.clone();
                for j in 0..5 {
                    psnap.queue[1 + j] = snap.queue[1 + perm[j]];
                    cf_stream.push(color_to_idx(psnap.queue[1 + j]) as u8);
                }
                verified_7bag_total += 1;
                let ok_7bag = verify_7bag_stream(&cf_stream);
                assert!(ok_7bag, "counterfactual permutation violated 7-bag!");
                verified_7bag_ok += 1;

                // Verify exact same bag_mask after the 5-piece window
                let mut rem_mask = 0x7Fu8;
                let rem_len = cf_stream.len() % 7;
                for &p in &cf_stream[cf_stream.len() - rem_len..] {
                    rem_mask &= !(1u8 << p);
                }
                if rem_mask == 0 {
                    rem_mask = 0x7F;
                }
                assert_eq!(rem_mask, bag_mask, "counterfactual permutation changed bag_mask!");

                let mut vq = [0u8; 6];
                for i in 0..6 {
                    vq[i] = color_to_idx(psnap.queue[i]) as u8;
                }
                let v_bc4 = IsMctsSearcher::eval_board_v_bc4(&sm, &fb, rem_g, hold0, &vq, bag_mask);
                bc4_vals.push(v_bc4);

                let r = searcher.search_with_ctx(&psnap, *ctx, &tcfg_crn);
                p_qs.push(r.best_q as f64);
                p_fps.push(r.best_place);
                p_cands.push(r.root_candidates);
            }

            let bc4_rng = bc4_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - bc4_vals.iter().copied().fold(f64::INFINITY, f64::min);
            if bc4_rng > bc4_max_alias_diff {
                bc4_max_alias_diff = bc4_rng;
            }

            let p_min = p_qs.iter().copied().fold(f64::INFINITY, f64::min);
            let p_max = p_qs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let p_mean = p_qs.iter().sum::<f64>() / p_qs.len() as f64;
            let p_sd = (p_qs.iter().map(|&x| (x - p_mean).powi(2)).sum::<f64>()
                / (p_qs.len() - 1) as f64)
                .sqrt();
            perm_ranges.push(p_max - p_min);
            perm_sds.push(p_sd);

            let mut any_flip = false;
            let mut first_flip_ak: Option<FastPlace> = None;
            if let Some(a0) = p_fps[0] {
                let mut a0_qs = Vec::new();
                for k in 0..perms.len() {
                    if let Some(&(_, _, q_a0_k, _)) = p_cands[k].iter().find(|c| fp_eq5(c.0, a0)) {
                        a0_qs.push(q_a0_k);
                        if k > 0 {
                            let reg = (q_a0_k - p_qs[k]).max(0.0);
                            perm_regrets.push(reg);
                        }
                    }
                    if k > 0 {
                        if let Some(ak) = p_fps[k] {
                            perm_pairs += 1;
                            if !fp_eq5(a0, ak) {
                                perm_flips += 1;
                                any_flip = true;
                                if first_flip_ak.is_none() {
                                    first_flip_ak = Some(ak);
                                }
                            }
                        }
                    }
                }
                if a0_qs.len() >= 2 {
                    let m = a0_qs.iter().sum::<f64>() / a0_qs.len() as f64;
                    let sd = (a0_qs.iter().map(|&x| (x - m).powi(2)).sum::<f64>()
                        / (a0_qs.len() - 1) as f64)
                        .sqrt();
                    let mn = a0_qs.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = a0_qs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    perm_fixed_sds.push(sd);
                    perm_fixed_ranges.push(mx - mn);
                }

                // --- C. Real G9 Stacker Continuation Cost (up to 25 flipped states) ---
                if let Some(ak) = first_flip_ak {
                    if real_g9_deltas.len() + real_g9_top_a0 + real_g9_top_ak < 25 {
                        let inp_a0 = eb_fin.fp_to_inputs(&snap.matrix, a0);
                        let inp_ak = eb_fin.fp_to_inputs(&snap.matrix, ak);
                        let (pc_a0, t_a0) = finish_real_g9(
                            st_stacker.clone(),
                            st_bag.clone(),
                            *st_ds,
                            inp_a0,
                            &fork_cfg,
                        );
                        let (pc_ak, t_ak) = finish_real_g9(
                            st_stacker.clone(),
                            st_bag.clone(),
                            *st_ds,
                            inp_ak,
                            &fork_cfg,
                        );
                        if t_a0 {
                            real_g9_top_a0 += 1;
                        }
                        if t_ak {
                            real_g9_top_ak += 1;
                        }
                        if !t_a0 && !t_ak {
                            // Positive = playing wrong-ordering move ak costs MORE real G9 pieces!
                            real_g9_deltas.push((pc_ak as f64) - (pc_a0 as f64));
                        }
                    }
                }
            }
            if any_flip {
                states_with_perm_flip += 1;
            }
        }

        let mean_se = |xs: &[f64]| -> (f64, f64) {
            if xs.is_empty() {
                return (f64::NAN, f64::NAN);
            }
            let m = xs.iter().sum::<f64>() / xs.len() as f64;
            let var = if xs.len() > 1 {
                xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
            } else {
                0.0
            };
            (m, (var / xs.len() as f64).sqrt())
        };
        let (nr_m, _) = mean_se(&noise_ranges);
        let (ns_m, _) = mean_se(&noise_sds);
        let (nfs_m, _) = mean_se(&noise_fixed_sds);
        let (pr_m, _) = mean_se(&perm_ranges);
        let (ps_m, _) = mean_se(&perm_sds);
        let (pfs_m, _) = mean_se(&perm_fixed_sds);
        let (pfr_m, _) = mean_se(&perm_fixed_ranges);
        let (reg_m, reg_se) = mean_se(&perm_regrets);
        let (g9_m, g9_se) = mean_se(&real_g9_deltas);

        println!(
            "NEXT5_GAP_DIAG_V2 (states={}, 7bag_verified={}/{}, bag_mask_eq=100%, wall={:.1}s):\n  \
             BC-4 max aliasing diff: {:.4} cp (exact 0.0000 expected)\n  \
             [Noise Control: same perm_0, 6 diff seeds]\n    \
               best_q range={:.1} cp | best_q SD={:.1} cp | fixed_cand_a0 SD={:.1} cp | root_flip={}/{} ({:.1}%)\n  \
             [True Paired-CRN 7-Bag Permutations: fixed ext_seed, same bag_mask]\n    \
               best_q range={:.1} cp ({:.2} pc) | best_q SD={:.1} cp | fixed_cand_a0 range={:.1} cp SD={:.1} cp\n    \
               cross-perm paired regret Q(a0|pk)-Q(ak|pk) (n={}): {:+.1}±{:.1} cp\n    \
               root_flip={}/{} ({:.1}%) | states with >=1 flip: {}/{} ({:.1}%)\n  \
             [Real G9 Stacker Continuation Cost on Flipped States (n={}, top: a0={} ak={})]\n    \
               delta(ak_wrong_order - a0_true_order) = {:+.2}±{:.2} real pieces",
            states.len(),
            verified_7bag_ok,
            verified_7bag_total,
            t0.elapsed().as_secs_f64(),
            bc4_max_alias_diff,
            nr_m,
            ns_m,
            nfs_m,
            noise_flips,
            noise_pairs,
            100.0 * noise_flips as f64 / noise_pairs.max(1) as f64,
            pr_m,
            pr_m / 100.0,
            ps_m,
            pfr_m,
            pfs_m,
            perm_regrets.len(),
            reg_m,
            reg_se,
            perm_flips,
            perm_pairs,
            100.0 * perm_flips as f64 / perm_pairs.max(1) as f64,
            states_with_perm_flip,
            states.len(),
            100.0 * states_with_perm_flip as f64 / states.len().max(1) as f64,
            real_g9_deltas.len(),
            real_g9_top_a0,
            real_g9_top_ak,
            g9_m,
            g9_se,
        );
        return;
    }

    if mode == "beam20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, bw, mpr) in &[
            ("BASE_5ply_b16", 16usize, 8usize),
            ("BASE_5ply_b32", 32, 12),
        ] {
            let mut b_cfg = BeamConfig::default();
            b_cfg.beam_width = bw;
            b_cfg.max_per_root = mpr;
            b_cfg.spatial_model = Some(sm.clone());
            b_cfg.spatial_no_pe_internal = true;
            b_cfg.root_pimc_worlds = 0;
            let (res, wall_s) = run_parallel(&seeds, |s| play_beam_seed(s, &b_cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "psd20" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sims, max_a, root_a) in &[
            ("FixedDAG_a10_s2400", 2400usize, 10usize, 16usize),
            ("FixedDAG_a6_s2400", 2400, 6, 16),
            ("FixedDAG_a4_s2400", 2400, 4, 16),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.max_actions = max_a;
            cfg.root_max_actions = root_a;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = true;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "walltime" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, sims, trans) in &[
            ("NoDAG_EG_s2400", 2400usize, false),
            ("FixedDAG_EG_s2400", 2400, true),
            ("FixedDAG_EG_s2650_eqW", 2650, true),
        ] {
            let mut cfg = base_m.clone();
            cfg.simulations = sims;
            cfg.split_tail_preview = false;
            cfg.use_endgame_solver = true;
            cfg.use_transposition = trans;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    if mode == "dag20" {
        let mut cfg = base_m.clone();
        cfg.split_tail_preview = false;
        cfg.use_endgame_solver = true;
        cfg.use_transposition = true;
        let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
        summarize("D_noSplit_EG_TransDAG", &res, wall_s, None);
        return;
    }

    if mode == "dag20_s4800" {
        let mut cfg = base_m.clone();
        cfg.simulations = 4800;
        cfg.split_tail_preview = false;
        cfg.use_endgame_solver = true;
        cfg.use_transposition = true;
        let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
        summarize("D_noSplit_EG_TransDAG_s4800", &res, wall_s, None);
        return;
    }

    if mode == "ablate" {
        let mut ref_res: Option<Vec<GameRes>> = None;
        for &(name, split_tail, eg, trans) in &[
            ("A_base_noSplit_noEG", false, false, false),
            ("B_fullNext5_splitTail", true, false, false),
            ("C_noSplit_EG", false, true, false),
            ("D_noSplit_EG_TransDAG", false, true, true),
            ("E_fullNext5_EG_TransDAG", true, true, true),
        ] {
            let mut cfg = base_m.clone();
            cfg.split_tail_preview = split_tail;
            cfg.use_endgame_solver = eg;
            cfg.use_transposition = trans;
            let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &cfg));
            summarize(name, &res, wall_s, ref_res.as_deref());
            if ref_res.is_none() {
                ref_res = Some(res);
            }
        }
        return;
    }

    // Default: compare BASE_5ply_b16 vs SO-ISMCTS
    let mut b5_cfg = BeamConfig::default();
    b5_cfg.beam_width = 16;
    b5_cfg.max_per_root = 8;
    b5_cfg.spatial_model = Some(sm.clone());
    b5_cfg.spatial_no_pe_internal = true;
    b5_cfg.root_pimc_worlds = 0;
    let (b5_res, b5_wall) = run_parallel(&seeds, |s| play_beam_seed(s, &b5_cfg));
    summarize("BASE_5ply_b16", &b5_res, b5_wall, None);

    let (res, wall_s) = run_parallel(&seeds, |s| play_ismcts_seed(s, &base_m));
    summarize("ISMCTS_s2400_d12_bell", &res, wall_s, Some(&b5_res));
}
