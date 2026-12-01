use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastShapeTable},
        spatial_val::SpatialValueModel,
        BagTracker, BeamConfig, FastAI, GameContext, IsMctsConfig, IsMctsSearcher, Snapshot,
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
    observable_at_turn_start: ObsStart,
    hold_used: bool,
    garbage_height_before_lock: u16,
    garbage_height_after_clear: u16,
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

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let x = *state;
    x ^ (x >> 33)
}

fn extend_7bag(q: &mut Vec<u8>, target_len: usize, seed: u64) {
    let mut rng = seed ^ 0x9E3779B97F4A7C15;
    let rem_in_bag = q.len() % 7;
    let mut bag = 0x7Fu8;
    if rem_in_bag > 0 {
        for &p in &q[(q.len() - rem_in_bag)..] {
            bag &= !(1u8 << p);
        }
        if bag == 0 {
            bag = 0x7F;
        }
    }
    while q.len() < target_len {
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
            if q.len() < target_len {
                q.push(p);
            }
        }
        bag = 0x7F;
    }
}

struct ExtractedSeed {
    name: String,
    polaris_pcs: usize,
    init_holes_bottom_up: Vec<u8>, // row 0..9
    spawn_holes: Vec<u8>,          // 91 subsequent spawned holes
    full_q: Vec<u8>,               // exact piece stream + 7-bag extension
}

fn extract_seed(path: &str, idx: usize) -> ExtractedSeed {
    let name = path
        .split('/')
        .last()
        .unwrap_or("?")
        .replace(".placements.json", "");
    let raw = fs::read_to_string(path).expect("read json");
    let pls: Vec<Placement> = serde_json::from_str(&raw).expect("parse json");
    let g0 = pls[0].garbage_height_before_lock as usize;
    let b0 = &pls[0].observable_at_turn_start.board_ascii;
    let mut init_holes_bottom_up = Vec::with_capacity(g0);
    for r in 0..g0 {
        let h = b0[19 - r].find('.').expect("hole in init garbage") as u8;
        init_holes_bottom_up.push(h);
    }
    let mut spawn_holes = Vec::with_capacity(100);
    for i in 1..pls.len() {
        let prev_after = pls[i - 1].garbage_height_after_clear as usize;
        let cur_before = pls[i].garbage_height_before_lock as usize;
        if cur_before > prev_after {
            let n_new = cur_before - prev_after;
            let bi = &pls[i].observable_at_turn_start.board_ascii;
            for k in 0..n_new {
                let r = n_new - 1 - k;
                let h = bi[19 - r].find('.').expect("hole in spawned garbage") as u8;
                spawn_holes.push(h);
            }
        }
    }
    assert_eq!(init_holes_bottom_up.len() + spawn_holes.len(), 100);

    let mut q: Vec<u8> = Vec::with_capacity(300);
    q.push(color_to_idx(parse_color(&pls[0].observable_at_turn_start.active_piece)) as u8);
    for p in &pls[0].observable_at_turn_start.visible_previews {
        q.push(color_to_idx(parse_color(p)) as u8);
    }
    for i in 1..pls.len() {
        let prev_hold = pls[i - 1].observable_at_turn_start.hold_piece.is_some();
        let used_hold = pls[i - 1].hold_used;
        let consumed = if !prev_hold && used_hold { 2 } else { 1 };
        let vis = &pls[i].observable_at_turn_start.visible_previews;
        if consumed == 1 {
            q.push(color_to_idx(parse_color(vis.last().unwrap())) as u8);
        } else {
            let n = vis.len();
            q.push(color_to_idx(parse_color(&vis[n - 2])) as u8);
            q.push(color_to_idx(parse_color(&vis[n - 1])) as u8);
        }
    }
    extend_7bag(&mut q, 320, (idx as u64 + 1) * 0x517CC1B727220A95);
    ExtractedSeed {
        name,
        polaris_pcs: pls.len(),
        init_holes_bottom_up,
        spawn_holes,
        full_q: q,
    }
}

fn spawn_garbage_rows(b: &mut FastBoard, num: usize, holes: &[u8], cursor: &mut usize) -> bool {
    if num == 0 {
        return false;
    }
    let cur_rows = b.rows as usize;
    if cur_rows + num >= 24 {
        return true;
    }
    for r in (0..cur_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let h = holes[*cursor];
        *cursor += 1;
        b.data[num - 1 - k] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = (cur_rows + num) as u8;
    b.garbage_rows = b.garbage_rows.saturating_add(num as u8);
    b.rows >= 20
}

fn init_board(seed: &ExtractedSeed) -> FastBoard {
    let mut b = FastBoard::empty();
    let g0 = seed.init_holes_bottom_up.len();
    for r in 0..g0 {
        let h = seed.init_holes_bottom_up[r];
        b.data[r] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = g0 as u8;
    b.garbage_rows = g0 as u8;
    b
}

struct PlayStats {
    pcs: usize,
    nds: usize,
    pure_nds: usize,
    mixed: usize,
    r_fin: usize,
    topout: bool,
    elapsed_s: f64,
}

fn play_ismcts(seed: &ExtractedSeed, cfg: &IsMctsConfig) -> PlayStats {
    let t0 = Instant::now();
    let fst = FastShapeTable::new_srs();
    let mut mcts = IsMctsSearcher::new_srs();
    let mut b = init_board(seed);
    let mut rem_g = 100u16;
    let mut hold: Option<u8> = None;
    let mut q_pos = 0usize;
    let mut hole_cursor = 0usize;
    let mut pcs = 0usize;
    let mut nds = 0usize;
    let mut pure_nds = 0usize;
    let mut mixed = 0usize;
    let mut bt = BagTracker::new();

    while rem_g > 0 && pcs < 280 && q_pos + 6 < seed.full_q.len() {
        let h_c = hold.map(|i| idx_to_color(i as usize));
        let vis_c: Vec<Color> = seed.full_q[q_pos..(q_pos + 6)]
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
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: true, elapsed_s: t0.elapsed().as_secs_f64() };
        };
        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
        let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
        pcs += 1;
        nds += lines.saturating_sub(ds) as usize;
        if ds == 0 && lines > 0 { pure_nds += 1; }
        if ds > 0 && lines > ds { mixed += 1; }
        rem_g = rem_g.saturating_sub(ds as u16);

        let cur = seed.full_q.get(q_pos).copied();
        if hold.is_some() {
            if fp.did_hold { hold = cur; q_pos += 1; } else { q_pos += 1; }
        } else if fp.did_hold {
            hold = cur; q_pos += 2;
        } else {
            q_pos += 1;
        }
        if rem_g == 0 {
            let r_fin: usize = (0..b.rows as usize)
                .map(|r| (b.data[r] & 0x3FF).count_ones() as usize)
                .sum();
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin, topout: false, elapsed_s: t0.elapsed().as_secs_f64() };
        }
        if b.rows >= 20 {
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: true, elapsed_s: t0.elapsed().as_secs_f64() };
        }
        let target_h = if lines > 0 { 4usize } else { 9usize };
        let g_cur = b.garbage_rows as usize;
        let unspawned = (rem_g as usize).saturating_sub(g_cur);
        let to_spawn = target_h.saturating_sub(g_cur).min(unspawned);
        if spawn_garbage_rows(&mut b, to_spawn, &seed.spawn_holes, &mut hole_cursor) {
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: true, elapsed_s: t0.elapsed().as_secs_f64() };
        }
    }
    PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: rem_g > 0, elapsed_s: t0.elapsed().as_secs_f64() }
}

fn play_pimc(seed: &ExtractedSeed, bcfg: &BeamConfig) -> PlayStats {
    let t0 = Instant::now();
    let fst = FastShapeTable::new_srs();
    let mut ai = FastAI::new(bcfg.clone());
    let mut b = init_board(seed);
    let mut rem_g = 100u16;
    let mut hold: Option<u8> = None;
    let mut q_pos = 0usize;
    let mut hole_cursor = 0usize;
    let mut pcs = 0usize;
    let mut nds = 0usize;
    let mut pure_nds = 0usize;
    let mut mixed = 0usize;
    let mut bt = BagTracker::new();

    while rem_g > 0 && pcs < 280 && q_pos + 6 < seed.full_q.len() {
        let h_c = hold.map(|i| idx_to_color(i as usize));
        let vis_c: Vec<Color> = seed.full_q[q_pos..(q_pos + 6)]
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
        let res = ai.search_with_ctx(&snap, ctx);
        let Some(br) = res else {
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: true, elapsed_s: t0.elapsed().as_secs_f64() };
        };
        let fp = br.best_place;
        let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
        let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
        pcs += 1;
        nds += lines.saturating_sub(ds) as usize;
        if ds == 0 && lines > 0 { pure_nds += 1; }
        if ds > 0 && lines > ds { mixed += 1; }
        rem_g = rem_g.saturating_sub(ds as u16);

        let cur = seed.full_q.get(q_pos).copied();
        if hold.is_some() {
            if fp.did_hold { hold = cur; q_pos += 1; } else { q_pos += 1; }
        } else if fp.did_hold {
            hold = cur; q_pos += 2;
        } else {
            q_pos += 1;
        }
        if rem_g == 0 {
            let r_fin: usize = (0..b.rows as usize)
                .map(|r| (b.data[r] & 0x3FF).count_ones() as usize)
                .sum();
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin, topout: false, elapsed_s: t0.elapsed().as_secs_f64() };
        }
        if b.rows >= 20 {
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: true, elapsed_s: t0.elapsed().as_secs_f64() };
        }
        let target_h = if lines > 0 { 4usize } else { 9usize };
        let g_cur = b.garbage_rows as usize;
        let unspawned = (rem_g as usize).saturating_sub(g_cur);
        let to_spawn = target_h.saturating_sub(g_cur).min(unspawned);
        if spawn_garbage_rows(&mut b, to_spawn, &seed.spawn_holes, &mut hole_cursor) {
            return PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: true, elapsed_s: t0.elapsed().as_secs_f64() };
        }
    }
    PlayStats { pcs, nds, pure_nds, mixed, r_fin: 0, topout: rem_g > 0, elapsed_s: t0.elapsed().as_secs_f64() }
}

#[derive(Deserialize)]
struct CompactSeed {
    name: String,
    polaris_pcs: usize,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
}

fn load_compact_seeds(path: &str) -> Vec<ExtractedSeed> {
    let raw = fs::read_to_string(path).expect("read compact seeds json");
    let items: Vec<CompactSeed> = serde_json::from_str(&raw).expect("parse compact seeds json");
    items
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let mut q: Vec<u8> = c
                .pieces
                .chars()
                .map(|ch| color_to_idx(Color::try_from(ch).expect("valid piece char")) as u8)
                .collect();
            extend_7bag(&mut q, 320, (i as u64 + 1) * 0x517CC1B727220A95);
            ExtractedSeed {
                name: c.name,
                polaris_pcs: c.polaris_pcs,
                init_holes_bottom_up: c.init_holes,
                spawn_holes: c.spawn_holes,
                full_q: q,
            }
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--pimc-json") {
        let json_path = args.get(pos + 1).expect("missing path after --pimc-json");
        let model_path = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("models/spatial_bc4.txt");
        let seeds = load_compact_seeds(json_path);
        let mut sm = SpatialValueModel::load_from_file(model_path).expect("load model");
        sm.prepare_fast();
        let sm = Arc::new(sm);
        let mut bcfg = BeamConfig::default();
        bcfg.spatial_model = Some(sm);
        bcfg.root_pimc_worlds = 16;
        bcfg.root_pimc_horizon = 8;
        bcfg.root_pimc_width = 28;
        bcfg.root_pimc_mlp_rerank_k = 56;
        bcfg.root_pimc_roots = 12;
        bcfg.root_pimc_cvar_pct = 25;
        bcfg.endgame_solver = true;
        bcfg.spatial_rerank_only = false;
        println!("=== EXACT {} POLARIS SEEDS: fullmlp_2stage_w16 ({}) ===", seeds.len(), model_path);
        let results: Vec<PlayStats> = std::thread::scope(|sc| {
            let handles: Vec<_> = seeds
                .iter()
                .map(|s| {
                    let cfg_ref = &bcfg;
                    sc.spawn(move || play_pimc(s, cfg_ref))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut sum_pol = 0usize;
        let mut sum_pcs = 0usize;
        let mut sum_pnds = 0usize;
        for (s, st) in seeds.iter().zip(results.iter()) {
            sum_pol += s.polaris_pcs;
            sum_pcs += st.pcs;
            sum_pnds += st.pure_nds;
            println!(
                "  {:7} | Pol={:3} | fullmlp_2stage_w16={:3} (d={:+3}, nds={:2}, pnds={:2}, mix={:2}, R={:2}, top={}, {:.1}s)",
                s.name, s.polaris_pcs, st.pcs, st.pcs as i64 - s.polaris_pcs as i64,
                st.nds, st.pure_nds, st.mixed, st.r_fin, st.topout, st.elapsed_s
            );
        }
        let n = seeds.len() as f64;
        println!(
            "  MEAN    | Pol={:.2} | fullmlp_2stage_w16={:.2} ({:+.2}, avg_pnds={:.1})",
            sum_pol as f64 / n,
            sum_pcs as f64 / n,
            (sum_pcs as f64 - sum_pol as f64) / n,
            sum_pnds as f64 / n
        );
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--ismcts-json") {
        let json_path = args.get(pos + 1).expect("missing path after --ismcts-json");
        let model_path = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("models/spatial_bc4.txt");
        let sims: usize = args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(36000);
        let seeds = load_compact_seeds(json_path);
        let mut sm = SpatialValueModel::load_from_file(model_path).expect("load model");
        sm.prepare_fast();
        let sm = Arc::new(sm);
        let mut cfg = IsMctsConfig::default();
        cfg.spatial_model = Some(sm);
        cfg.simulations = sims;
        cfg.max_depth = 16;
        cfg.backup_mode = 1;
        cfg.split_tail_preview = false;
        cfg.steady_g4 = true;
        cfg.use_endgame_solver = true;
        cfg.use_transposition = true;
        cfg.dag_propagate_parents = true;
        cfg.cpw_alpha = 0.0;
        println!("=== PREFIX-EXACT {} POLARIS SEEDS: SO-ISMCTS s={} ({}) ===", seeds.len(), sims, model_path);
        let results: Vec<PlayStats> = std::thread::scope(|sc| {
            let handles: Vec<_> = seeds
                .iter()
                .map(|s| {
                    let cfg_ref = &cfg;
                    sc.spawn(move || play_ismcts(s, cfg_ref))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut sum_pol = 0usize;
        let mut sum_pcs = 0usize;
        let mut sum_pnds = 0usize;
        for (s, st) in seeds.iter().zip(results.iter()) {
            sum_pol += s.polaris_pcs;
            sum_pcs += st.pcs;
            sum_pnds += st.pure_nds;
            println!(
                "  {:7} | Pol={:3} | SO_s{}={:3} (d={:+3}, nds={:2}, pnds={:2}, mix={:2}, R={:2}, top={}, {:.1}s)",
                s.name, s.polaris_pcs, sims, st.pcs, st.pcs as i64 - s.polaris_pcs as i64,
                st.nds, st.pure_nds, st.mixed, st.r_fin, st.topout, st.elapsed_s
            );
        }
        let n = seeds.len() as f64;
        println!(
            "  MEAN    | Pol={:.2} | SO_s{}={:.2} ({:+.2}, avg_pnds={:.1})",
            sum_pol as f64 / n,
            sims,
            sum_pcs as f64 / n,
            (sum_pcs as f64 - sum_pol as f64) / n,
            sum_pnds as f64 / n
        );
        return;
    }

    let run_pimc_only_g1 = args.iter().any(|a| a == "--pimc-g1");
    let run_wide_beam = args.iter().any(|a| a == "--wide-beam");
    let dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5b8bc3a0-1602-4bc4-854f-7876246961f1/scratch/jrr/all7";
    let mut paths: Vec<String> = fs::read_dir(dir)
        .expect("read all7")
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().to_string())
        .filter(|p| p.ends_with(".json"))
        .collect();
    paths.sort();

    let seeds: Vec<ExtractedSeed> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| extract_seed(p, i))
        .collect();

    let mut bc4 = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
    bc4.prepare_fast();
    let bc4 = Arc::new(bc4);

    let mut elite = SpatialValueModel::load_from_file("models/spatial_m5005_elite.txt").expect("load elite");
    elite.prepare_fast();
    let elite = Arc::new(elite);

    if run_wide_beam {
        for &(tag, bw, mpr, rerank_only) in &[
            ("BC4_DetBeam_b240_linRerank", 240usize, 40usize, true),
            ("BC4_DetBeam_b120_FULLMLP", 120usize, 24usize, false),
        ] {
            let mut bcfg = BeamConfig::default();
            bcfg.spatial_model = Some(bc4.clone());
            bcfg.beam_width = bw;
            bcfg.max_per_root = mpr;
            bcfg.spatial_rerank_only = rerank_only;
            bcfg.bag_det_extend = true;
            bcfg.endgame_solver = true;
            bcfg.root_pimc_worlds = 0;
            println!("=== {} (Exact 7 Polaris Seeds, ZERO PIMC) ===", tag);
            let mut sum_pcs = 0usize;
            let mut sum_pol = 0usize;
            let mut sum_pnds = 0usize;
            for s in &seeds {
                let st = play_pimc(s, &bcfg);
                sum_pcs += st.pcs;
                sum_pol += s.polaris_pcs;
                sum_pnds += st.pure_nds;
                println!(
                    "  {:7} | Pol={:3} | {}={:3} (d={:+3}, nds={:2}, pnds={:2}, R={:2}, top={}, {:.1}s)",
                    s.name, s.polaris_pcs, tag, st.pcs, st.pcs as i64 - s.polaris_pcs as i64,
                    st.nds, st.pure_nds, st.r_fin, st.topout, st.elapsed_s
                );
            }
            let n = seeds.len() as f64;
            println!(
                "  MEAN    | Pol={:.2} | {}={:.2} ({:+.2}, avg_pnds={:.1})\n",
                sum_pol as f64 / n, tag, sum_pcs as f64 / n, (sum_pcs as f64 - sum_pol as f64) / n,
                sum_pnds as f64 / n
            );
        }
        return;
    }

    if run_pimc_only_g1 {
        let mut bcfg = BeamConfig::default();
        bcfg.spatial_model = Some(bc4.clone());
        bcfg.root_pimc_worlds = 16;
        bcfg.root_pimc_horizon = 8;
        bcfg.root_pimc_width = 28;
        bcfg.root_pimc_mlp_rerank_k = 56;
        bcfg.root_pimc_roots = 12;
        bcfg.root_pimc_cvar_pct = 25;
        bcfg.endgame_solver = true;
        bcfg.spatial_rerank_only = false;
        let st = play_pimc(&seeds[0], &bcfg);
        println!(
            "g1_162 | Polaris=162 | BC4_fullmlp_2stage_w16={} (nds={} pnds={} mix={} R_fin={} top={} | {:.1}s)",
            st.pcs, st.nds, st.pure_nds, st.mixed, st.r_fin, st.topout, st.elapsed_s
        );
        return;
    }

    let mut cfg_bc4 = IsMctsConfig::default();
    cfg_bc4.spatial_model = Some(bc4.clone());
    cfg_bc4.simulations = 2400;
    cfg_bc4.max_depth = 12;
    cfg_bc4.backup_mode = 1;
    cfg_bc4.split_tail_preview = false;
    cfg_bc4.steady_g4 = true;
    cfg_bc4.use_endgame_solver = true;
    cfg_bc4.use_transposition = true;
    cfg_bc4.dag_propagate_parents = true;
    cfg_bc4.cpw_alpha = 0.0;

    let mut cfg_el = cfg_bc4.clone();
    cfg_el.spatial_model = Some(elite.clone());

    println!("=== EXACT 7 POLARIS SEEDS LITMUS TEST (SO-ISMCTS s=2400) ===");
    let mut sum_pol = 0usize;
    let mut sum_bc4 = 0usize;
    let mut sum_el = 0usize;
    for s in &seeds {
        let sb = play_ismcts(s, &cfg_bc4);
        let se = play_ismcts(s, &cfg_el);
        sum_pol += s.polaris_pcs;
        sum_bc4 += sb.pcs;
        sum_el += se.pcs;
        println!(
            "  {:7} | Polaris={:3} | BC4_s2400={:3} (d={:+3}, nds={:2}, pnds={:2}, R={:2}, {:.1}s) | Elite_s2400={:3} (d={:+3}, nds={:2}, pnds={:2}, R={:2}, {:.1}s)",
            s.name,
            s.polaris_pcs,
            sb.pcs, sb.pcs as i64 - s.polaris_pcs as i64, sb.nds, sb.pure_nds, sb.r_fin, sb.elapsed_s,
            se.pcs, se.pcs as i64 - s.polaris_pcs as i64, se.nds, se.pure_nds, se.r_fin, se.elapsed_s
        );
    }
    let n = seeds.len() as f64;
    println!(
        "  MEAN    | Polaris={:.2} | BC4_s2400={:.2} ({:+.2}) | Elite_s2400={:.2} ({:+.2})",
        sum_pol as f64 / n,
        sum_bc4 as f64 / n,
        (sum_bc4 as f64 - sum_pol as f64) / n,
        sum_el as f64 / n,
        (sum_el as f64 - sum_pol as f64) / n,
    );
}
