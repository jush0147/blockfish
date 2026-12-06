//! Pinned Champion Mass Legal 100L Cheese Race Simulator (`100001..=105000`).
//!
//! Locked Champion configuration (zero search-parameter or model drift):
//! - ResNet model:  models/polaris195_m5005_resnet_c48b4_u.pt
//!                  SHA-256: e62a515d290b714ae4b96cfe228eb25b1e3fcf9d1e5f3b084a4b816261e9ce9d
//! - BC-4 prefilter: models/spatial_bc4.txt
//!                  SHA-256: d99ae1f07e629e95e115f30fb3e46fecee20eb3d14c5b9e2a94dc52da1238412
//! - Search:        beam.rs fullmlp_2stage_w16_resnet
//!                  H=8, W=16, B=28, K=56, CVaR=25, alpha=80%, PIMC_ENDGAME=0, PIMC_NESTED_G=0
//! - Legal rules:   block-stacker Guideline SRS, p=5 previews, 100L cheese (min_h=4, max_h=9),
//!                  PRNG rand_pcg::Pcg64Mcg::seed_from_u64(seed) — 100% identical to BC-4 `939cb506`.
//!
//! Supports:
//! - `--resume` seed deduplication against existing JSONL output
//! - Immediate per-game flush to `--output` JSONL and `--trajectories` JSONL (full trajectories)
//! - Individual `.replay.json` files for elite/PB games (`--replay-dir`, `--replay-threshold`)
//! - `--max-minutes` graceful checkpoint stop
//! - `--verify-bc4-replay <path>` mechanical parity check against BC-4 `bc4-mass-legal-m5005` replays

use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{BeamConfig, FastAI, SpatialValueModel},
    Input, StackerExt as _,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Instant;

const SCHEMA_VERSION: &str = "champ_mass_legal_v1";
const RECORD_TYPE: &str = "local_legal_sim_block_stacker";
const BC4_BASELINE_COMMIT: &str = "939cb506a2e5fb9e86f289b86a51162d05afbf2d";
const PINNED_BC4_MODEL: &str = "models/spatial_bc4.txt";
const PINNED_BC4_SHA256: &str =
    "d99ae1f07e629e95e115f30fb3e46fecee20eb3d14c5b9e2a94dc52da1238412";
const PINNED_RESNET_MODEL: &str = "models/polaris195_m5005_resnet_c48b4_u.pt";
const PINNED_RESNET_SHA256: &str =
    "e62a515d290b714ae4b96cfe228eb25b1e3fcf9d1e5f3b084a4b816261e9ce9d";

// Minimal self-contained SHA-256 (FIPS 180-4) for pinned model verification.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in &h {
        out.push_str(&format!("{:08x}", word));
    }
    out
}

fn input_name(inp: Input) -> &'static str {
    match inp {
        Input::Left => "Left",
        Input::Right => "Right",
        Input::CW => "CW",
        Input::CCW => "CCW",
        Input::SD => "SD",
        Input::HD => "HD",
        Input::Hold => "Hold",
    }
}

fn parse_input_name(s: &str) -> Input {
    match s {
        "Left" => Input::Left,
        "Right" => Input::Right,
        "CW" => Input::CW,
        "CCW" => Input::CCW,
        "SD" => Input::SD,
        "HD" => Input::HD,
        "Hold" => Input::Hold,
        other => panic!("unknown input name: {}", other),
    }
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

fn h1_info(stacker: &Stacker) -> (Option<u16>, usize, usize, usize) {
    let g = garbage_rows(stacker);
    if g == 0 {
        return (None, 0, 0, 0);
    }
    let mut row_g_minus_1 = [false; 10];
    let mut col_h = [0u16; 10];
    let mut blocks_over = 0usize;
    let mut cells_above = 0usize;
    for ((r, c), _) in stacker.matrix() {
        if r == g - 1 {
            row_g_minus_1[c as usize] = true;
        }
        if r >= g {
            cells_above += 1;
        }
        col_h[c as usize] = col_h[c as usize].max(r + 1);
    }
    let h1_col = (0..10u16).find(|&c| !row_g_minus_1[c as usize]);
    let mut chute_min = 0usize;
    if let Some(c1) = h1_col {
        for ((r, c), _) in stacker.matrix() {
            if r >= g && c == c1 {
                blocks_over += 1;
            }
        }
        let lh = if c1 == 0 {
            99
        } else {
            col_h[(c1 - 1) as usize].saturating_sub(g) as usize
        };
        let rh = if c1 == 9 {
            99
        } else {
            col_h[(c1 + 1) as usize].saturating_sub(g) as usize
        };
        chute_min = lh.min(rh);
    }
    (h1_col, blocks_over, chute_min, cells_above)
}

#[derive(Clone, Serialize)]
struct SearchConfigMeta {
    engine: &'static str,
    mode: &'static str,
    legal_preview: usize,
    beam_width: usize,
    max_per_root: usize,
    rollout_top_k: usize,
    endgame_wide: bool,
    bag_det_extend: bool,
    endgame_solver: bool,
    simulate_cheese_spawn: bool,
    spatial_rerank_only: bool,
    spatial_no_pe_internal: bool,
    root_pimc_prescreen_worlds: usize,
    root_pimc_roots: usize,
    root_pimc_worlds: usize,
    root_pimc_horizon: usize,
    root_pimc_width: usize,
    root_pimc_margin: i64,
    root_pimc_weight_pct: i64,
    root_pimc_steady_g4: bool,
    root_pimc_cvar_pct: i64,
    root_pimc_mlp_rerank_k: usize,
    resnet_blend_pct: i64,
    resnet_is_residual: bool,
    resnet_no_trans: bool,
    resnet_root_propose: usize,
    pimc_endgame: bool,
    root_pimc_nested_groups: usize,
    resnet_dtype: &'static str,
}

impl SearchConfigMeta {
    fn pinned() -> Self {
        Self {
            engine: "blockfish-engine/src/ai/beam.rs",
            mode: "fullmlp_2stage_w16_resnet",
            legal_preview: 5,
            beam_width: 80,
            max_per_root: 16,
            rollout_top_k: 0,
            endgame_wide: true,
            bag_det_extend: true,
            endgame_solver: true,
            simulate_cheese_spawn: true,
            spatial_rerank_only: false,
            spatial_no_pe_internal: true,
            root_pimc_prescreen_worlds: 0,
            root_pimc_roots: 12,
            root_pimc_worlds: 16,
            root_pimc_horizon: 8,
            root_pimc_width: 28,
            root_pimc_margin: 400,
            root_pimc_weight_pct: 100,
            root_pimc_steady_g4: false,
            root_pimc_cvar_pct: 25,
            root_pimc_mlp_rerank_k: 56,
            resnet_blend_pct: 80,
            resnet_is_residual: false,
            resnet_no_trans: false,
            resnet_root_propose: 0,
            pimc_endgame: false,
            root_pimc_nested_groups: 0,
            resnet_dtype: "fp16_fast",
        }
    }
}

#[derive(Clone, Serialize)]
struct RulesetMeta {
    simulator: &'static str,
    ruleset: &'static str,
    cols: usize,
    rows: usize,
    visible_rows: usize,
    previews: usize,
    garbage_total: usize,
    garbage_min_height: usize,
    garbage_max_height: usize,
    prng: &'static str,
}

impl RulesetMeta {
    fn pinned() -> Self {
        Self {
            simulator: "block-stacker",
            ruleset: "guideline (support/guideline.json)",
            cols: 10,
            rows: 25,
            visible_rows: 20,
            previews: 5,
            garbage_total: 100,
            garbage_min_height: 4,
            garbage_max_height: 9,
            prng: "rand_pcg::Pcg64Mcg::seed_from_u64(seed)",
        }
    }
}

#[derive(Clone, Serialize)]
struct Diagnostics {
    nds: usize,
    zds: usize,
    ds1: usize,
    ds_cov_next: usize,
    zds_h1_cov: usize,
    zds_g0: usize,
    zds_end: usize,
    zds_open_o: usize,
    zds_open_nar: usize,
    zds_open_wide: usize,
    avg_stack_cells: f64,
    holds_used: usize,
}

#[derive(Clone, Serialize)]
struct GameRecord {
    schema_version: &'static str,
    record_type: &'static str,
    seed: u64,
    status: &'static str,
    completed_100l: bool,
    pieces: usize,
    lines_cleared: usize,
    ds_cleared: usize,
    elapsed_sec: f64,
    resnet_model: &'static str,
    resnet_sha256: &'static str,
    bc4_model: &'static str,
    bc4_sha256: &'static str,
    bc4_baseline_commit: &'static str,
    git_commit: String,
    batch_id: String,
    search_config: SearchConfigMeta,
    ruleset: RulesetMeta,
    diagnostics: Diagnostics,
}

#[derive(Clone, Serialize, Deserialize)]
struct MoveStep {
    step: usize,
    cur: char,
    hold_before: Option<char>,
    queue_p5: String,
    did_hold: bool,
    placed_piece: char,
    inputs: Vec<String>,
    lines_cleared: usize,
    ds_cleared: usize,
    ds_total: usize,
    g_rows_before: u16,
    rem_g_before: u16,
    h1_col_before: Option<u16>,
    blocks_over_h1: usize,
    cells_above_g: usize,
}

#[derive(Clone, Serialize)]
struct GameReplay {
    record: GameRecord,
    moves: Vec<MoveStep>,
}

#[derive(Deserialize)]
struct Bc4ReplayRecord {
    seed: u64,
    pieces: usize,
    lines_cleared: usize,
    ds_cleared: usize,
}

#[derive(Deserialize)]
struct Bc4Replay {
    record: Bc4ReplayRecord,
    moves: Vec<MoveStep>,
}

#[derive(Serialize)]
struct BatchManifest {
    schema_version: &'static str,
    batch_id: String,
    git_commit: String,
    bc4_baseline_commit: &'static str,
    resnet_model: &'static str,
    resnet_sha256: &'static str,
    bc4_model: &'static str,
    bc4_sha256: &'static str,
    requested_count: usize,
    completed_count: usize,
    skipped_resume_count: usize,
    missing_seeds: Vec<u64>,
    stopped_by_time_guard: bool,
    wall_elapsed_sec: f64,
}

/// Exact locked Champion `BeamConfig`, 100% matching `bench_legal.rs` `fullmlp_2stage_w16_resnet`.
fn build_pinned_champion_config(sm_full: Arc<SpatialValueModel>, resnet_sock: String) -> BeamConfig {
    let mut c = BeamConfig::default();
    c.beam_width = 80;
    c.max_per_root = 16;
    c.rollout_top_k = 0;
    c.endgame_wide = true;
    c.no_g_credit = 0;
    c.value_fast_micro = 0;
    c.bag_det_extend = true;
    c.endgame_solver = true;
    c.simulate_cheese_spawn = true;
    c.spatial_model = Some(sm_full);
    c.prefilter_model = None;
    c.spatial_rerank_only = false;
    c.spatial_no_pe_internal = true;
    c.root_pimc_prescreen_worlds = 0;
    c.root_pimc_roots = 12;
    c.root_pimc_worlds = 16;
    c.root_pimc_horizon = 8;
    c.root_pimc_width = 28;
    c.root_pimc_margin = 400;
    c.root_pimc_weight_pct = 100;
    c.root_pimc_steady_g4 = false;
    c.root_pimc_cvar_pct = 25;
    c.root_pimc_mlp_rerank_k = 56;
    c.resnet_sock = Some(resnet_sock);
    c.resnet_blend_pct = 80;
    c.resnet_is_residual = false;
    c.resnet_no_trans = false;
    c.resnet_root_propose = 0;
    c.pimc_endgame = false;
    c.root_pimc_nested_groups = 0;
    c.root_pimc_nested_no_share = false;
    c
}

fn new_legal_stacker(seed: u64) -> Stacker {
    let rules = Ruleset::guideline();
    assert_eq!(rules.previews, 5, "legal preview count must be 5");
    assert_eq!(rules.cols, 10, "matrix cols must be 10");

    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    assert_eq!(game_cfg.garbage.min_height, 4);
    assert_eq!(game_cfg.garbage.max_height, 9);

    let stacker = Stacker::new(rules.into(), game_cfg);
    assert_eq!(stacker.prng_seed(), seed);
    stacker
}

fn verify_bc4_replay_parity(path: &Path) {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path.display(), e));
    let replay: Bc4Replay = serde_json::from_reader(BufReader::new(f))
        .unwrap_or_else(|e| panic!("parse {}: {}", path.display(), e));
    let seed = replay.record.seed;
    let mut stacker = new_legal_stacker(seed);
    let mut ds_total = 0usize;
    let mut lines_total = 0usize;
    for mv in &replay.moves {
        let snap = stacker.snapshot().expect("snapshot available");
        let queue_p5: String = snap.queue.iter().map(|c| c.as_char()).collect();
        let g_rows = garbage_rows(&stacker);
        let (h1_col, blocks_over, _, cells_above) = h1_info(&stacker);
        assert_eq!(
            queue_p5, mv.queue_p5,
            "seed {} step {}: queue_p5 mismatch ({} vs {})",
            seed, mv.step, queue_p5, mv.queue_p5
        );
        assert_eq!(
            g_rows, mv.g_rows_before,
            "seed {} step {}: g_rows mismatch ({} vs {})",
            seed, mv.step, g_rows, mv.g_rows_before
        );
        assert_eq!(
            h1_col, mv.h1_col_before,
            "seed {} step {}: h1_col mismatch ({:?} vs {:?})",
            seed, mv.step, h1_col, mv.h1_col_before
        );
        assert_eq!(
            blocks_over, mv.blocks_over_h1,
            "seed {} step {}: blocks_over_h1 mismatch",
            seed, mv.step
        );
        assert_eq!(
            cells_above, mv.cells_above_g,
            "seed {} step {}: cells_above_g mismatch",
            seed, mv.step
        );

        let mut inputs: Vec<Input> = mv.inputs.iter().map(|s| parse_input_name(s)).collect();
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        lines_total += lines;
        ds_total += ds;
        assert_eq!(lines, mv.lines_cleared, "seed {} step {}: lines mismatch", seed, mv.step);
        assert_eq!(ds, mv.ds_cleared, "seed {} step {}: ds mismatch", seed, mv.step);
        assert_eq!(ds_total, mv.ds_total, "seed {} step {}: ds_total mismatch", seed, mv.step);
    }
    assert_eq!(replay.moves.len(), replay.record.pieces);
    assert_eq!(lines_total, replay.record.lines_cleared);
    assert_eq!(ds_total, replay.record.ds_cleared);
    println!(
        "BC4_REPLAY_PARITY_OK: {} | seed={} pieces={} lines={} ds={} (100% move-by-move queue + hole + rules match)",
        path.display(),
        seed,
        replay.record.pieces,
        lines_total,
        ds_total
    );
}

#[derive(Clone)]
struct RunMeta {
    batch_id: String,
    git_commit: String,
}

fn play_legal_seed_with_trace(
    seed: u64,
    cfg: &BeamConfig,
    meta: &RunMeta,
) -> (GameRecord, Vec<MoveStep>) {
    let t0 = Instant::now();
    let mut stacker = new_legal_stacker(seed);
    let mut ai = FastAI::new(cfg.clone());

    let mut pieces = 0usize;
    let mut lines_total = 0usize;
    let mut ds_total = 0usize;
    let mut nds = 0usize;
    let mut zds = 0usize;
    let mut ds1 = 0usize;
    let mut ds_cov_next = 0usize;
    let mut zds_h1_cov = 0usize;
    let mut zds_g0 = 0usize;
    let mut zds_end = 0usize;
    let mut zds_open_o = 0usize;
    let mut zds_open_nar = 0usize;
    let mut zds_open_wide = 0usize;
    let mut cells_sum = 0usize;
    let mut holds_used = 0usize;

    let mut moves: Vec<MoveStep> = Vec::with_capacity(240);

    while ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = stacker.snapshot().expect("snapshot available");
        // Strict legal p=5 check: 1 current piece + at most 5 next previews = 6.
        assert!(
            snap.queue.len() <= 6,
            "illegal preview length: {}",
            snap.queue.len()
        );
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let (h1_col, blocks_over, chute_min, cells_above) = h1_info(&stacker);
        cells_sum += cells_above;

        let cur_c = snap.queue[0].as_char();
        let hold_before = snap.hold.map(|c| c.as_char());
        let eff_hold_c = snap
            .hold
            .or_else(|| snap.queue.get(1).copied())
            .map(|c| c.as_char());
        let queue_p5: String = snap.queue.iter().map(|c| c.as_char()).collect();

        let res = match ai.best_move(&snap, Some(g_rows), Some(rem_g)) {
            Some(r) => r,
            None => break,
        };
        let input_names: Vec<String> = res.inputs.iter().map(|&i| input_name(i).to_string()).collect();
        let mut inputs = res.inputs;
        assert_eq!(inputs.pop(), Some(Input::HD));
        let did_hold = inputs.first() == Some(&Input::Hold);
        if did_hold {
            holds_used += 1;
        }
        let placed_c = if did_hold {
            eff_hold_c.unwrap_or(cur_c)
        } else {
            cur_c
        };

        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        pieces += 1;
        lines_total += lines;
        ds_total += ds;
        nds += lines.saturating_sub(ds);

        if ds > 0 {
            ds1 += ds;
            let (_, new_bo, _, _) = h1_info(&stacker);
            if new_bo > 0 {
                ds_cov_next += 1;
            }
        } else {
            zds += 1;
            if rem_g <= 7 && rem_g == g_rows {
                zds_end += 1;
            } else if g_rows == 0 {
                zds_g0 += 1;
            } else if blocks_over > 0 {
                zds_h1_cov += 1;
            } else {
                let is_o = placed_c == 'O';
                let has_i = cur_c == 'I' || eff_hold_c == Some('I');
                if is_o {
                    zds_open_o += 1;
                } else if chute_min >= 1 && !has_i {
                    zds_open_nar += 1;
                } else {
                    zds_open_wide += 1;
                }
            }
        }

        moves.push(MoveStep {
            step: pieces,
            cur: cur_c,
            hold_before,
            queue_p5,
            did_hold,
            placed_piece: placed_c,
            inputs: input_names,
            lines_cleared: lines,
            ds_cleared: ds,
            ds_total,
            g_rows_before: g_rows,
            rem_g_before: rem_g,
            h1_col_before: h1_col,
            blocks_over_h1: blocks_over,
            cells_above_g: cells_above,
        });
    }

    let completed_100l = ds_total >= 100;
    let status = if completed_100l { "completed" } else { "topout" };
    let elapsed_sec = t0.elapsed().as_secs_f64();

    let record = GameRecord {
        schema_version: SCHEMA_VERSION,
        record_type: RECORD_TYPE,
        seed,
        status,
        completed_100l,
        pieces,
        lines_cleared: lines_total,
        ds_cleared: ds_total,
        elapsed_sec,
        resnet_model: PINNED_RESNET_MODEL,
        resnet_sha256: PINNED_RESNET_SHA256,
        bc4_model: PINNED_BC4_MODEL,
        bc4_sha256: PINNED_BC4_SHA256,
        bc4_baseline_commit: BC4_BASELINE_COMMIT,
        git_commit: meta.git_commit.clone(),
        batch_id: meta.batch_id.clone(),
        search_config: SearchConfigMeta::pinned(),
        ruleset: RulesetMeta::pinned(),
        diagnostics: Diagnostics {
            nds,
            zds,
            ds1,
            ds_cov_next,
            zds_h1_cov,
            zds_g0,
            zds_end,
            zds_open_o,
            zds_open_nar,
            zds_open_wide,
            avg_stack_cells: cells_sum as f64 / pieces.max(1) as f64,
            holds_used,
        },
    };

    (record, moves)
}

fn load_existing_seeds(path: &Path) -> HashSet<u64> {
    let mut set = HashSet::new();
    let Ok(f) = File::open(path) else {
        return set;
    };
    let reader = BufReader::new(f);
    for line in reader.lines().flatten() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(seed) = v
                .get("seed")
                .and_then(|s| s.as_u64())
                .or_else(|| v.get("record").and_then(|r| r.get("seed")).and_then(|s| s.as_u64()))
            {
                set.insert(seed);
            }
        }
    }
    set
}

fn load_done_seeds_file(path: &Path) -> HashSet<u64> {
    let mut set = HashSet::new();
    let Ok(f) = File::open(path) else {
        return set;
    };
    for line in BufReader::new(f).lines().flatten() {
        if let Ok(s) = line.trim().parse::<u64>() {
            set.insert(s);
        }
    }
    set
}

fn write_replay(dir: &Path, replay: &GameReplay) {
    let fname = format!(
        "seed_{}_pcs_{}.replay.json",
        replay.record.seed, replay.record.pieces
    );
    let path = dir.join(fname);
    let f = File::create(&path).expect("create replay file");
    serde_json::to_writer(BufWriter::new(f), replay).expect("write replay json");
}

struct CliOpts {
    verify_bc4_replay: Option<PathBuf>,
    seed_start: Option<u64>,
    seed_end: Option<u64>,
    seeds_list: Vec<u64>,
    output: Option<PathBuf>,
    trajectories: Option<PathBuf>,
    done_seeds_file: Option<PathBuf>,
    manifest: Option<PathBuf>,
    replay_dir: Option<PathBuf>,
    replay_threshold: usize,
    resnet_sock: Option<String>,
    resnet_model: PathBuf,
    bc4_model: PathBuf,
    batch_id: String,
    git_commit: String,
    threads: Option<usize>,
    resume: bool,
    max_minutes: Option<f64>,
}

fn parse_cli() -> CliOpts {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut verify_bc4_replay = None;
    let mut seed_start = None;
    let mut seed_end = None;
    let mut seeds_list = Vec::new();
    let mut output = None;
    let mut trajectories = None;
    let mut done_seeds_file = None;
    let mut manifest = None;
    let mut replay_dir = None;
    let mut replay_threshold = 172usize;
    let mut resnet_sock = std::env::var("RESNET_SOCK").ok();
    let mut resnet_model = PathBuf::from(PINNED_RESNET_MODEL);
    let mut bc4_model = PathBuf::from(PINNED_BC4_MODEL);
    let mut batch_id = String::from("batch-001");
    let mut git_commit = std::env::var("GIT_COMMIT").unwrap_or_else(|_| "unknown".to_string());
    let mut threads = None;
    let mut resume = false;
    let mut max_minutes = None;

    let mut i = 0;
    while i < args.len() {
        let k = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> String {
            *idx += 1;
            args.get(*idx)
                .unwrap_or_else(|| {
                    eprintln!("Missing value for {}", flag);
                    std::process::exit(2);
                })
                .clone()
        };
        match k {
            "--verify-bc4-replay" => verify_bc4_replay = Some(PathBuf::from(next_val(&mut i, k))),
            "--seed-start" => {
                seed_start = Some(next_val(&mut i, k).parse().expect("invalid --seed-start"))
            }
            "--seed-end" => {
                seed_end = Some(next_val(&mut i, k).parse().expect("invalid --seed-end"))
            }
            "--seeds" => {
                for tok in next_val(&mut i, k).split(',') {
                    let t = tok.trim();
                    if !t.is_empty() {
                        seeds_list.push(t.parse().expect("invalid seed in --seeds"));
                    }
                }
            }
            "--output" => output = Some(PathBuf::from(next_val(&mut i, k))),
            "--trajectories" => trajectories = Some(PathBuf::from(next_val(&mut i, k))),
            "--done-seeds-file" => done_seeds_file = Some(PathBuf::from(next_val(&mut i, k))),
            "--manifest" => manifest = Some(PathBuf::from(next_val(&mut i, k))),
            "--replay-dir" => replay_dir = Some(PathBuf::from(next_val(&mut i, k))),
            "--replay-threshold" => {
                replay_threshold = next_val(&mut i, k)
                    .parse()
                    .expect("invalid --replay-threshold")
            }
            "--resnet-sock" => resnet_sock = Some(next_val(&mut i, k)),
            "--resnet-model" => resnet_model = PathBuf::from(next_val(&mut i, k)),
            "--bc4-model" => bc4_model = PathBuf::from(next_val(&mut i, k)),
            "--batch-id" => batch_id = next_val(&mut i, k),
            "--git-commit" => git_commit = next_val(&mut i, k),
            "--threads" => {
                threads = Some(next_val(&mut i, k).parse().expect("invalid --threads"))
            }
            "--resume" => resume = true,
            "--max-minutes" => {
                max_minutes = Some(next_val(&mut i, k).parse().expect("invalid --max-minutes"))
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }

    CliOpts {
        verify_bc4_replay,
        seed_start,
        seed_end,
        seeds_list,
        output,
        trajectories,
        done_seeds_file,
        manifest,
        replay_dir,
        replay_threshold,
        resnet_sock,
        resnet_model,
        bc4_model,
        batch_id,
        git_commit,
        threads,
        resume,
        max_minutes,
    }
}

fn main() {
    let opts = parse_cli();

    if let Some(ref replay_path) = opts.verify_bc4_replay {
        verify_bc4_replay_parity(replay_path);
        return;
    }

    let output = opts.output.clone().expect("--output is required");
    let resnet_sock = opts
        .resnet_sock
        .clone()
        .expect("--resnet-sock or RESNET_SOCK env var is required");

    // 1. Verify BOTH pinned model SHA-256s strictly
    let bc4_bytes = fs::read(&opts.bc4_model)
        .unwrap_or_else(|e| panic!("read {}: {}", opts.bc4_model.display(), e));
    let actual_bc4_sha = sha256_hex(&bc4_bytes);
    assert_eq!(
        actual_bc4_sha, PINNED_BC4_SHA256,
        "BC-4 model SHA-256 mismatch!"
    );

    let resnet_bytes = fs::read(&opts.resnet_model)
        .unwrap_or_else(|e| panic!("read {}: {}", opts.resnet_model.display(), e));
    let actual_resnet_sha = sha256_hex(&resnet_bytes);
    assert_eq!(
        actual_resnet_sha, PINNED_RESNET_SHA256,
        "Champion ResNet model SHA-256 mismatch!"
    );

    // 2. Build deduplicated requested seed list (and guard sealed test20 40001..=40020)
    let mut requested_seeds: Vec<u64> = Vec::new();
    let mut seen_req = HashSet::new();
    if !opts.seeds_list.is_empty() {
        for &s in &opts.seeds_list {
            if seen_req.insert(s) {
                requested_seeds.push(s);
            }
        }
    } else if let (Some(s0), Some(s1)) = (opts.seed_start, opts.seed_end) {
        assert!(s0 <= s1, "--seed-start ({}) must be <= --seed-end ({})", s0, s1);
        for s in s0..=s1 {
            requested_seeds.push(s);
        }
    } else {
        eprintln!("FATAL: specify either --seeds or both --seed-start and --seed-end");
        std::process::exit(2);
    }
    for &s in &requested_seeds {
        assert!(
            !(40001..=40020).contains(&s),
            "REFUSED: seed {} is in sealed test20 (40001..=40020)!",
            s
        );
    }

    // 3. Resume support: only skip seeds verified present in BOTH games.jsonl AND trajectories
    let already_done = if opts.resume {
        if let Some(ref dsf) = opts.done_seeds_file {
            load_done_seeds_file(dsf)
        } else {
            let out_seeds = load_existing_seeds(&output);
            if let Some(ref tpath) = opts.trajectories {
                let traj_seeds = load_existing_seeds(tpath);
                out_seeds.intersection(&traj_seeds).copied().collect()
            } else {
                out_seeds
            }
        }
    } else {
        HashSet::new()
    };
    let pending_seeds: Vec<u64> = requested_seeds
        .iter()
        .copied()
        .filter(|s| !already_done.contains(s))
        .collect();
    let skipped_resume_count = requested_seeds.len() - pending_seeds.len();

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create output parent dir");
        }
    }
    if let Some(ref tpath) = opts.trajectories {
        if let Some(parent) = tpath.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create trajectories parent dir");
            }
        }
    }
    if let Some(ref rdir) = opts.replay_dir {
        fs::create_dir_all(rdir).expect("create replay dir");
    }

    // 4. Load BC-4 prefilter & construct locked Champion BeamConfig
    let mut sm_full_val = SpatialValueModel::load_from_file(
        opts.bc4_model.to_str().expect("valid utf-8 bc4 model path"),
    )
    .expect("load pinned spatial_bc4.txt");
    sm_full_val.prepare_fast();
    let cfg = build_pinned_champion_config(Arc::new(sm_full_val), resnet_sock.clone());

    let meta = RunMeta {
        batch_id: opts.batch_id.clone(),
        git_commit: opts.git_commit.clone(),
    };

    let workers = opts
        .threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2)
        })
        .max(1)
        .min(pending_seeds.len().max(1));

    println!("=== Champion Mass Legal Simulator (Pinned H=8 W=16 B=28 K=56 CVaR=25 a=80% fp16 --fast) ===");
    println!("  batch_id:        {}", meta.batch_id);
    println!("  git_commit:      {}", meta.git_commit);
    println!("  resnet_sha256:   {} (VERIFIED)", actual_resnet_sha);
    println!("  bc4_sha256:      {} (VERIFIED)", actual_bc4_sha);
    println!("  resnet_sock:     {}", resnet_sock);
    println!(
        "  seeds:           requested={} skipped_resume={} pending={} workers={}",
        requested_seeds.len(),
        skipped_resume_count,
        pending_seeds.len(),
        workers
    );
    println!("  output:          {}", output.display());
    if let Some(ref tpath) = opts.trajectories {
        println!("  trajectories:    {}", tpath.display());
    }
    if let Some(m) = opts.max_minutes {
        println!("  max_minutes:     {:.1}", m);
    }
    let _ = std::io::stdout().flush();

    let out_file = OpenOptions::new()
        .create(true)
        .append(opts.resume)
        .write(true)
        .truncate(!opts.resume)
        .open(&output)
        .expect("open output jsonl");
    let writer = Mutex::new(BufWriter::new(out_file));

    let traj_writer: Option<Mutex<BufWriter<File>>> = opts.trajectories.as_ref().map(|tp| {
        let tf = OpenOptions::new()
            .create(true)
            .append(opts.resume)
            .write(true)
            .truncate(!opts.resume)
            .open(tp)
            .expect("open trajectories jsonl");
        Mutex::new(BufWriter::new(tf))
    });

    let completed_set = Mutex::new(already_done);
    let batch_best: Mutex<Option<GameReplay>> = Mutex::new(None);
    let stopped_by_time_guard = std::sync::atomic::AtomicBool::new(false);
    let next_idx = AtomicUsize::new(0);
    let wall_t0 = Instant::now();

    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| loop {
                if let Some(max_min) = opts.max_minutes {
                    if wall_t0.elapsed().as_secs_f64() >= max_min * 60.0 {
                        stopped_by_time_guard.store(true, Ordering::Relaxed);
                        break;
                    }
                }
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= pending_seeds.len() {
                    break;
                }
                let seed = pending_seeds[i];
                let (rec, moves) = play_legal_seed_with_trace(seed, &cfg, &meta);

                // Write & flush FULL TRAJECTORY FIRST so games.jsonl never outruns saved trajectories
                let replay = GameReplay {
                    record: rec.clone(),
                    moves,
                };
                if let Some(ref tw) = traj_writer {
                    let mut w = tw.lock().unwrap();
                    serde_json::to_writer(&mut *w, &replay).expect("serialize replay");
                    writeln!(w).expect("write newline");
                    w.flush().expect("flush trajectories");
                }

                // Flush summary JSONL SECOND
                {
                    let mut w = writer.lock().unwrap();
                    serde_json::to_writer(&mut *w, &rec).expect("serialize game record");
                    writeln!(w).expect("write newline");
                    w.flush().expect("flush jsonl");
                }

                if rec.completed_100l {
                    if let Some(ref rdir) = opts.replay_dir {
                        if rec.pieces <= opts.replay_threshold {
                            write_replay(rdir, &replay);
                        }
                    }
                    let mut best = batch_best.lock().unwrap();
                    let is_better = match best.as_ref() {
                        None => true,
                        Some(prev) => {
                            rec.pieces < prev.record.pieces
                                || (rec.pieces == prev.record.pieces
                                    && rec.seed < prev.record.seed)
                        }
                    };
                    if is_better {
                        *best = Some(replay);
                    }
                }

                completed_set.lock().unwrap().insert(seed);

                println!(
                    "  [seed {:7}] status={:<9} pcs={:3} ds={:3} lines={:3} holds={:2} game={:5.1}s wall={:6.1}s",
                    rec.seed,
                    rec.status,
                    rec.pieces,
                    rec.ds_cleared,
                    rec.lines_cleared,
                    rec.diagnostics.holds_used,
                    rec.elapsed_sec,
                    wall_t0.elapsed().as_secs_f64()
                );
                let _ = std::io::stdout().flush();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    if let Some(ref rdir) = opts.replay_dir {
        if let Some(best) = batch_best.into_inner().unwrap() {
            if best.record.pieces > opts.replay_threshold {
                write_replay(rdir, &best);
            }
        }
    }

    let done_seeds = completed_set.into_inner().unwrap();
    let missing_seeds: Vec<u64> = requested_seeds
        .iter()
        .copied()
        .filter(|s| !done_seeds.contains(s))
        .collect();
    let completed_count = requested_seeds.len() - missing_seeds.len();
    let hit_guard = stopped_by_time_guard.load(Ordering::Relaxed);

    if let Some(ref mpath) = opts.manifest {
        if let Some(parent) = mpath.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create manifest parent dir");
            }
        }
        let manifest = BatchManifest {
            schema_version: SCHEMA_VERSION,
            batch_id: opts.batch_id,
            git_commit: opts.git_commit,
            bc4_baseline_commit: BC4_BASELINE_COMMIT,
            resnet_model: PINNED_RESNET_MODEL,
            resnet_sha256: PINNED_RESNET_SHA256,
            bc4_model: PINNED_BC4_MODEL,
            bc4_sha256: PINNED_BC4_SHA256,
            requested_count: requested_seeds.len(),
            completed_count,
            skipped_resume_count,
            missing_seeds: missing_seeds.clone(),
            stopped_by_time_guard: hit_guard,
            wall_elapsed_sec: wall_t0.elapsed().as_secs_f64(),
        };
        let f = File::create(mpath).expect("create manifest file");
        serde_json::to_writer_pretty(f, &manifest).expect("write manifest");
    }

    println!(
        "=== Batch Done: {}/{} completed (skipped_resume={}, missing={}, time_guard={}, wall={:.1}s) ===",
        completed_count,
        requested_seeds.len(),
        skipped_resume_count,
        missing_seeds.len(),
        hit_guard,
        wall_t0.elapsed().as_secs_f64()
    );
}
