//! Unmodified Upstream Vanilla Blockfish Legal 100L Cheese Race Benchmark Runner.
//!
//! Pinned official upstream commit:
//!   https://github.com/blockfish/blockfish @ 739953f9331b7648f269fc52cff5aae330108ccd
//!
//! Strictly preserves upstream Blockfish's original:
//! - B* search (`blockfish-engine/src/ai/b_star.rs`)
//! - Static evaluation & weights (`blockfish-engine/src/ai/eval.rs`, `Parameters::default() = 5,10,10,10`)
//! - Default search budget (`Config::default().search_limit = 50_000`)
//! - Move selection (`race.rs`: `analysis.all_moves().min_by(|&m, &n| analysis.cmp(m, n))`)
//! - Legal `p=5` visibility (`Stacker::snapshot()`, asserting `snap.queue.len() <= 6` on every move)
//!
//! Also provides `--verify-existing-replay <path>` to verify bit-for-bit simulator compatibility
//! (SRS, Hold, 7-bag PRNG, cheese hole generation) against BC-4 M5005 replays.

use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{ai::AI, Config as BFConfig, Input, StackerExt as _};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Mutex,
};
use std::time::Instant;

const SCHEMA_VERSION: &str = "vanilla_blockfish_legal_v1";
const RECORD_TYPE: &str = "local_legal_sim_block_stacker";
const UPSTREAM_REPO: &str = "blockfish/blockfish";
const UPSTREAM_COMMIT: &str = "739953f9331b7648f269fc52cff5aae330108ccd";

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

fn parse_input_token(tok: &str) -> Option<Input> {
    match tok {
        "Left" => Some(Input::Left),
        "Right" => Some(Input::Right),
        "CW" => Some(Input::CW),
        "CCW" => Some(Input::CCW),
        "SD" => Some(Input::SD),
        "HD" => Some(Input::HD),
        "Hold" => Some(Input::Hold),
        _ => None,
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

fn h1_info(stacker: &Stacker) -> (Option<u16>, usize, usize) {
    let g = garbage_rows(stacker);
    if g == 0 {
        return (None, 0, 0);
    }
    let mut row_g_minus_1 = [false; 10];
    let mut blocks_over = 0usize;
    let mut cells_above = 0usize;
    for ((r, c), _) in stacker.matrix() {
        if r == g - 1 {
            row_g_minus_1[c as usize] = true;
        }
        if r >= g {
            cells_above += 1;
        }
    }
    let h1_col = (0..10u16).find(|&c| !row_g_minus_1[c as usize]);
    if let Some(c1) = h1_col {
        for ((r, c), _) in stacker.matrix() {
            if r >= g && c == c1 {
                blocks_over += 1;
            }
        }
    }
    (h1_col, blocks_over, cells_above)
}

#[derive(Clone, Serialize)]
struct SearchConfigMeta {
    engine: &'static str,
    upstream_repo: &'static str,
    upstream_commit: &'static str,
    config_str: String,
    search_limit: usize,
    row_factor: i64,
    piece_estimate_factor: i64,
    i_dependency_factor: i64,
    piece_penalty: i64,
    legal_preview: usize,
    observes_garbage_rows: bool,
    simulates_cheese_spawn: bool,
}

impl SearchConfigMeta {
    fn from_default() -> Self {
        let cfg = BFConfig::default();
        assert_eq!(cfg.search_limit, 50_000);
        assert_eq!(cfg.parameters.row_factor, 5);
        assert_eq!(cfg.parameters.piece_estimate_factor, 10);
        assert_eq!(cfg.parameters.i_dependency_factor, 10);
        assert_eq!(cfg.parameters.piece_penalty, 10);
        Self {
            engine: "upstream blockfish-engine/src/ai/b_star.rs + eval.rs",
            upstream_repo: UPSTREAM_REPO,
            upstream_commit: UPSTREAM_COMMIT,
            config_str: format!("{}", cfg),
            search_limit: cfg.search_limit,
            row_factor: cfg.parameters.row_factor,
            piece_estimate_factor: cfg.parameters.piece_estimate_factor,
            i_dependency_factor: cfg.parameters.i_dependency_factor,
            piece_penalty: cfg.parameters.piece_penalty,
            legal_preview: 5,
            observes_garbage_rows: false,
            simulates_cheese_spawn: false,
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
    holds_used: usize,
    avg_stack_cells: f64,
    total_nodes: usize,
    total_iterations: usize,
    avg_move_ms: f64,
    p95_move_ms: f64,
    max_move_ms: f64,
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
    upstream_commit: &'static str,
    git_commit: String,
    batch_id: String,
    shard_id: usize,
    runner_job_id: String,
    search_config: SearchConfigMeta,
    ruleset: RulesetMeta,
    diagnostics: Diagnostics,
}

#[derive(Clone, Serialize)]
struct MoveStep {
    step: usize,
    cur: char,
    hold_before: Option<char>,
    queue_p5: String,
    did_hold: bool,
    placed_piece: char,
    inputs: Vec<&'static str>,
    lines_cleared: usize,
    ds_cleared: usize,
    ds_total: usize,
    g_rows_before: u16,
    rem_g_before: u16,
    h1_col_before: Option<u16>,
    blocks_over_h1: usize,
    cells_above_g: usize,
    move_ms: f64,
    nodes: usize,
}

#[derive(Clone, Serialize)]
struct GameReplay {
    record: GameRecord,
    moves: Vec<MoveStep>,
}

#[derive(Serialize)]
struct ShardManifest {
    schema_version: &'static str,
    upstream_commit: &'static str,
    batch_id: String,
    shard_id: usize,
    runner_job_id: String,
    git_commit: String,
    requested_count: usize,
    completed_count: usize,
    skipped_resume_count: usize,
    missing_seeds: Vec<u64>,
    stopped_by_time_guard: bool,
    wall_elapsed_sec: f64,
}

#[derive(Clone)]
struct RunMeta {
    batch_id: String,
    shard_id: usize,
    runner_job_id: String,
    git_commit: String,
}

fn percentile_f64(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let k = (sorted.len() - 1) as f64 * (p / 100.0);
    let f = k.floor() as usize;
    let c = k.ceil() as usize;
    if f == c {
        sorted[f]
    } else {
        sorted[f] + (sorted[c] - sorted[f]) * (k - f as f64)
    }
}

fn play_vanilla_seed(seed: u64, meta: &RunMeta) -> (GameRecord, Vec<MoveStep>) {
    let t0 = Instant::now();
    let rules = Ruleset::guideline();
    assert_eq!(rules.previews, 5, "legal preview count must be 5");
    assert_eq!(rules.cols, 10, "matrix cols must be 10");

    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    assert_eq!(game_cfg.garbage.min_height, 4);
    assert_eq!(game_cfg.garbage.max_height, 9);

    let mut stacker = Stacker::new(rules.into(), game_cfg);
    assert_eq!(stacker.prng_seed(), seed);

    // Strictly unmodified upstream Blockfish AI with default config (50/5,10,10,10)
    let mut ai = AI::new(BFConfig::default());

    let mut pieces = 0usize;
    let mut lines_total = 0usize;
    let mut ds_total = 0usize;
    let mut nds = 0usize;
    let mut zds = 0usize;
    let mut holds_used = 0usize;
    let mut cells_sum = 0usize;
    let mut total_nodes = 0usize;
    let mut total_iterations = 0usize;
    let mut move_ms_list: Vec<f64> = Vec::with_capacity(256);
    let mut moves: Vec<MoveStep> = Vec::with_capacity(256);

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
        let (h1_col, blocks_over, cells_above) = h1_info(&stacker);
        cells_sum += cells_above;

        let cur_c = stacker.current_piece_type().unwrap();
        let hold_before = stacker.held();
        let mut queue_p5 = String::with_capacity(6);
        queue_p5.push(cur_c);
        for &p in stacker.next() {
            queue_p5.push(p);
        }

        let move_t0 = Instant::now();
        let mut analysis = ai.analyze(snap);
        analysis.wait();
        let move_ms = move_t0.elapsed().as_secs_f64() * 1000.0;
        let st = analysis.stats().unwrap_or_default();
        total_nodes += st.nodes;
        total_iterations += st.iterations;

        let move_id = match analysis.all_moves().min_by(|&m, &n| analysis.cmp(m, n)) {
            Some(m) => m,
            None => break,
        };
        let mut inputs = analysis.suggestion(move_id, 1).inputs;
        let input_names: Vec<&'static str> = inputs.iter().map(|&i| input_name(i)).collect();
        assert_eq!(inputs.pop(), Some(Input::HD));
        let did_hold = inputs.first() == Some(&Input::Hold);
        if did_hold {
            holds_used += 1;
        }

        stacker.run(inputs);
        let placed_c = stacker.current_piece_type().unwrap_or(cur_c);
        let (lines, ds) = stacker.hard_drop();
        pieces += 1;
        lines_total += lines;
        ds_total += ds;
        nds += lines.saturating_sub(ds);
        if ds == 0 {
            zds += 1;
        }
        move_ms_list.push(move_ms);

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
            move_ms,
            nodes: st.nodes,
        });
    }

    let completed_100l = ds_total >= 100;
    let status = if completed_100l { "completed" } else { "topout" };
    let elapsed_sec = t0.elapsed().as_secs_f64();

    let mut sorted_ms = move_ms_list.clone();
    sorted_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg_move_ms = if move_ms_list.is_empty() {
        0.0
    } else {
        move_ms_list.iter().sum::<f64>() / (move_ms_list.len() as f64)
    };
    let p95_move_ms = percentile_f64(&sorted_ms, 95.0);
    let max_move_ms = sorted_ms.last().copied().unwrap_or(0.0);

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
        upstream_commit: UPSTREAM_COMMIT,
        git_commit: meta.git_commit.clone(),
        batch_id: meta.batch_id.clone(),
        shard_id: meta.shard_id,
        runner_job_id: meta.runner_job_id.clone(),
        search_config: SearchConfigMeta::from_default(),
        ruleset: RulesetMeta::pinned(),
        diagnostics: Diagnostics {
            nds,
            zds,
            holds_used,
            avg_stack_cells: cells_sum as f64 / pieces.max(1) as f64,
            total_nodes,
            total_iterations,
            avg_move_ms,
            p95_move_ms,
            max_move_ms,
        },
    };

    (record, moves)
}

// Replay compatibility verifier against existing BC-4 / Champion replays
#[derive(Deserialize)]
struct ExtReplayFile {
    record: ExtReplayRecord,
    moves: Vec<ExtReplayMove>,
}

#[derive(Deserialize)]
struct ExtReplayRecord {
    seed: u64,
    pieces: usize,
    lines_cleared: usize,
    ds_cleared: usize,
}

#[derive(Deserialize)]
struct ExtReplayMove {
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
}

fn verify_existing_replay(path: &Path) {
    let raw = fs::read_to_string(path).expect("read replay file");
    let rf: ExtReplayFile = serde_json::from_str(&raw).expect("parse replay json");
    let rules = Ruleset::guideline();
    let mut cfg = BSConfig::default();
    cfg.garbage.total_lines = Some(100);
    cfg.prng_seed = Some(rf.record.seed);
    let mut stacker = Stacker::new(rules.into(), cfg);

    let mut lines_total = 0usize;
    let mut ds_total = 0usize;

    for (idx, m) in rf.moves.iter().enumerate() {
        let step = idx + 1;
        assert_eq!(m.step, step, "step mismatch");
        let cur = stacker.current_piece_type().expect("current piece");
        assert_eq!(cur, m.cur, "cur mismatch at step {}", step);
        assert_eq!(stacker.held(), m.hold_before, "hold mismatch at step {}", step);
        let mut q = String::with_capacity(6);
        q.push(cur);
        for &p in stacker.next() {
            q.push(p);
        }
        assert_eq!(q, m.queue_p5, "queue_p5 mismatch at step {}", step);
        let mut inps: Vec<Input> = m
            .inputs
            .iter()
            .map(|t| parse_input_token(t).expect("valid input"))
            .collect();
        assert_eq!(inps.pop(), Some(Input::HD));
        assert_eq!(inps.first() == Some(&Input::Hold), m.did_hold);
        stacker.run(inps);
        assert_eq!(
            stacker.current_piece_type(),
            Some(m.placed_piece),
            "placed_piece mismatch at step {}",
            step
        );
        let (lc, ds) = stacker.hard_drop();
        lines_total += lc;
        ds_total += ds;
        assert_eq!(lc, m.lines_cleared, "lines_cleared mismatch at step {}", step);
        assert_eq!(ds, m.ds_cleared, "ds_cleared mismatch at step {}", step);
        assert_eq!(ds_total, m.ds_total, "ds_total mismatch at step {}", step);
    }
    assert_eq!(rf.moves.len(), rf.record.pieces);
    assert_eq!(lines_total, rf.record.lines_cleared);
    assert_eq!(ds_total, rf.record.ds_cleared);
    println!(
        "SIMULATOR COMPATIBILITY VERIFIED OK: {} (seed={} pieces={} lines={} ds={}/100)",
        path.display(),
        rf.record.seed,
        rf.record.pieces,
        lines_total,
        ds_total
    );
}

fn load_existing_seeds(path: &Path) -> HashSet<u64> {
    let mut done = HashSet::new();
    if !path.exists() {
        return done;
    }
    if let Ok(f) = File::open(path) {
        for line in BufReader::new(f).lines().flatten() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(s) = v.get("seed").and_then(|x| x.as_u64()) {
                    done.insert(s);
                }
            }
        }
    }
    done
}

fn write_replay(dir: &Path, replay: &GameReplay) {
    fs::create_dir_all(dir).expect("create replay dir");
    let fname = format!(
        "seed_{}_pcs_{}.replay.json",
        replay.record.seed, replay.record.pieces
    );
    let path = dir.join(fname);
    let f = File::create(&path).expect("create replay file");
    let mut w = BufWriter::new(f);
    serde_json::to_writer_pretty(&mut w, replay).expect("serialize replay");
    w.flush().expect("flush replay");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seed_start: Option<u64> = None;
    let mut seed_end: Option<u64> = None;
    let mut seeds_list: Vec<u64> = Vec::new();
    let mut output: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut replay_dir: Option<PathBuf> = None;
    let mut replay_threshold: usize = 9999; // default: save all replays for 100-game baseline
    let mut batch_id = String::from("local");
    let mut shard_id = 0usize;
    let mut runner_job_id = std::env::var("GITHUB_RUN_ID")
        .ok()
        .map(|rid| {
            let job = std::env::var("GITHUB_JOB").unwrap_or_else(|_| "job".to_string());
            format!("{}/{}", rid, job)
        })
        .unwrap_or_else(|| "local".to_string());
    let mut git_commit =
        std::env::var("GITHUB_SHA").unwrap_or_else(|_| UPSTREAM_COMMIT.to_string());
    let mut threads: Option<usize> = None;
    let mut resume = false;
    let mut max_minutes: Option<f64> = None;
    let mut verify_replay_path: Option<PathBuf> = None;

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
            "--verify-existing-replay" => {
                verify_replay_path = Some(PathBuf::from(next_val(&mut i, k)))
            }
            "--seed-start" => {
                seed_start = Some(next_val(&mut i, k).parse().expect("invalid --seed-start"))
            }
            "--seed-end" => {
                seed_end = Some(next_val(&mut i, k).parse().expect("invalid --seed-end"))
            }
            "--seeds" => {
                let raw = next_val(&mut i, k);
                for tok in raw.split(',') {
                    let t = tok.trim();
                    if !t.is_empty() {
                        seeds_list.push(t.parse().expect("invalid seed in --seeds"));
                    }
                }
            }
            "--output" => output = Some(PathBuf::from(next_val(&mut i, k))),
            "--manifest" => manifest = Some(PathBuf::from(next_val(&mut i, k))),
            "--replay-dir" => replay_dir = Some(PathBuf::from(next_val(&mut i, k))),
            "--replay-threshold" => {
                replay_threshold = next_val(&mut i, k)
                    .parse()
                    .expect("invalid --replay-threshold")
            }
            "--batch-id" => batch_id = next_val(&mut i, k),
            "--shard-id" => {
                shard_id = next_val(&mut i, k).parse().expect("invalid --shard-id")
            }
            "--runner-job-id" => runner_job_id = next_val(&mut i, k),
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

    if let Some(ref p) = verify_replay_path {
        verify_existing_replay(p);
        return;
    }

    let output = output.expect("--output is required");
    let mut requested_seeds: Vec<u64> = Vec::new();
    let mut seen = HashSet::new();
    if !seeds_list.is_empty() {
        for s in &seeds_list {
            if seen.insert(*s) {
                requested_seeds.push(*s);
            }
        }
    } else if let (Some(s0), Some(s1)) = (seed_start, seed_end) {
        assert!(s0 <= s1, "--seed-start must be <= --seed-end");
        for s in s0..=s1 {
            requested_seeds.push(s);
        }
    } else {
        eprintln!("Specify either --seeds or --seed-start/--seed-end");
        std::process::exit(2);
    }

    let already_done = if resume {
        load_existing_seeds(&output)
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
            fs::create_dir_all(parent).expect("create output dir");
        }
    }
    if let Some(ref rdir) = replay_dir {
        fs::create_dir_all(rdir).expect("create replay dir");
    }

    let meta = RunMeta {
        batch_id: batch_id.clone(),
        shard_id,
        runner_job_id: runner_job_id.clone(),
        git_commit: git_commit.clone(),
    };

    let workers = threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2)
        })
        .max(1)
        .min(pending_seeds.len().max(1));

    println!("=== Vanilla Upstream Blockfish Legal p=5 Simulator (50/5,10,10,10) ===");
    println!("  upstream_commit:  {}", UPSTREAM_COMMIT);
    println!("  batch_id:         {} | shard_id: {}", batch_id, shard_id);
    println!(
        "  seeds:            requested={} skipped_resume={} pending={} workers={}",
        requested_seeds.len(),
        skipped_resume_count,
        pending_seeds.len(),
        workers
    );
    let _ = std::io::stdout().flush();

    let out_file = OpenOptions::new()
        .create(true)
        .append(resume)
        .write(true)
        .truncate(!resume)
        .open(&output)
        .expect("open output jsonl");
    let writer = Mutex::new(BufWriter::new(out_file));
    let completed_set = Mutex::new(already_done);
    let shard_best: Mutex<Option<GameReplay>> = Mutex::new(None);
    let stopped_by_time_guard = AtomicBool::new(false);
    let next_idx = AtomicUsize::new(0);
    let wall_t0 = Instant::now();

    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(sc.spawn(|| loop {
                if let Some(max_min) = max_minutes {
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
                let (rec, moves) = play_vanilla_seed(seed, &meta);

                {
                    let mut w = writer.lock().unwrap();
                    serde_json::to_writer(&mut *w, &rec).expect("serialize game record");
                    writeln!(w).expect("write newline");
                    w.flush().expect("flush jsonl");
                }

                if rec.completed_100l {
                    let replay = GameReplay {
                        record: rec.clone(),
                        moves,
                    };
                    if let Some(ref rdir) = replay_dir {
                        if rec.pieces <= replay_threshold {
                            write_replay(rdir, &replay);
                        }
                    }
                    let mut best = shard_best.lock().unwrap();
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
                    "  [seed {:7}] status={:<9} pcs={:3} ds={:3} lines={:3} holds={:2} avg_ms={:5.1} game={:5.1}s wall={:6.1}s",
                    rec.seed,
                    rec.status,
                    rec.pieces,
                    rec.ds_cleared,
                    rec.lines_cleared,
                    rec.diagnostics.holds_used,
                    rec.diagnostics.avg_move_ms,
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

    if let Some(ref rdir) = replay_dir {
        if let Some(best) = shard_best.into_inner().unwrap() {
            if best.record.pieces > replay_threshold {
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

    if let Some(ref mpath) = manifest {
        if let Some(parent) = mpath.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create manifest parent dir");
            }
        }
        let m = ShardManifest {
            schema_version: SCHEMA_VERSION,
            upstream_commit: UPSTREAM_COMMIT,
            batch_id,
            shard_id,
            runner_job_id,
            git_commit,
            requested_count: requested_seeds.len(),
            completed_count,
            skipped_resume_count,
            missing_seeds: missing_seeds.clone(),
            stopped_by_time_guard: hit_guard,
            wall_elapsed_sec: wall_t0.elapsed().as_secs_f64(),
        };
        let f = File::create(mpath).expect("create manifest file");
        serde_json::to_writer_pretty(f, &m).expect("write manifest");
    }

    println!(
        "=== Shard Done: {}/{} completed (missing={}, time_guard={}, wall={:.1}s) ===",
        completed_count,
        requested_seeds.len(),
        missing_seeds.len(),
        hit_guard,
        wall_t0.elapsed().as_secs_f64()
    );
}
