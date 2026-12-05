use super::{
    cheese_val::LearnedValueModel,
    fast::{
        color_to_idx, idx_to_color, FastBoard, FastPlace, FastPlaceGen, FastShapeTable,
        EMPTY_ROW,
    },
    fast_eval::{eval_fast_with_bag, EvalWeights},
    spatial_val::SpatialValueModel,
    Snapshot,
};
use crate::{finesse::FinesseFinder, shape::ShapeTable, BasicMatrix, Color, Input};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();

#[inline]
fn prof_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| {
        std::env::var("PROFILE_BEAM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

static PROF_CALLS: AtomicU64 = AtomicU64::new(0);
static PROF_PGEN_NS: AtomicU64 = AtomicU64::new(0);
static PROF_PGEN_CNT: AtomicU64 = AtomicU64::new(0);
static PROF_EXPAND_PRE_NS: AtomicU64 = AtomicU64::new(0);
static PROF_PRE_EVALS: AtomicU64 = AtomicU64::new(0);
static PROF_SORT_DEDUP_NS: AtomicU64 = AtomicU64::new(0);
static PROF_PACK_NS: AtomicU64 = AtomicU64::new(0);
static PROF_IPC_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static PROF_IPC_CALLS: AtomicU64 = AtomicU64::new(0);
static PROF_IPC_BOARDS: AtomicU64 = AtomicU64::new(0);
static PROF_STAGE2_NS: AtomicU64 = AtomicU64::new(0);
static PROF_TOTAL_LOCKSTEP_NS: AtomicU64 = AtomicU64::new(0);
static PROF_PLY_TOT: [AtomicU64; 12] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
static PROF_PLY_UNIQ: [AtomicU64; 12] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];

static NESTED_GROUPS_TOTAL: AtomicU64 = AtomicU64::new(0);
static NESTED_FULL_SURVIVE: AtomicU64 = AtomicU64::new(0);
static NESTED_IMPUTED_SLOTS: AtomicU64 = AtomicU64::new(0);
static NESTED_TOTAL_SLOTS: AtomicU64 = AtomicU64::new(0);
static NESTED_SURV_BIDS_SUM: AtomicU64 = AtomicU64::new(0);
static NESTED_BEAM_NODES: AtomicU64 = AtomicU64::new(0);
static NESTED_DUP_BOARD_NODES: AtomicU64 = AtomicU64::new(0);

pub fn reset_beam_profile() {
    PROF_CALLS.store(0, Ordering::Relaxed);
    PROF_PGEN_NS.store(0, Ordering::Relaxed);
    PROF_PGEN_CNT.store(0, Ordering::Relaxed);
    PROF_EXPAND_PRE_NS.store(0, Ordering::Relaxed);
    PROF_PRE_EVALS.store(0, Ordering::Relaxed);
    PROF_SORT_DEDUP_NS.store(0, Ordering::Relaxed);
    PROF_PACK_NS.store(0, Ordering::Relaxed);
    PROF_IPC_WAIT_NS.store(0, Ordering::Relaxed);
    PROF_IPC_CALLS.store(0, Ordering::Relaxed);
    PROF_IPC_BOARDS.store(0, Ordering::Relaxed);
    PROF_STAGE2_NS.store(0, Ordering::Relaxed);
    PROF_TOTAL_LOCKSTEP_NS.store(0, Ordering::Relaxed);
    for i in 0..12 {
        PROF_PLY_TOT[i].store(0, Ordering::Relaxed);
        PROF_PLY_UNIQ[i].store(0, Ordering::Relaxed);
    }
    NESTED_GROUPS_TOTAL.store(0, Ordering::Relaxed);
    NESTED_FULL_SURVIVE.store(0, Ordering::Relaxed);
    NESTED_IMPUTED_SLOTS.store(0, Ordering::Relaxed);
    NESTED_TOTAL_SLOTS.store(0, Ordering::Relaxed);
    NESTED_SURV_BIDS_SUM.store(0, Ordering::Relaxed);
    NESTED_BEAM_NODES.store(0, Ordering::Relaxed);
    NESTED_DUP_BOARD_NODES.store(0, Ordering::Relaxed);
}

pub fn print_beam_profile(label: &str) {
    let ng_tot = NESTED_GROUPS_TOTAL.load(Ordering::Relaxed);
    if ng_tot > 0 {
        let full = NESTED_FULL_SURVIVE.load(Ordering::Relaxed);
        let imp = NESTED_IMPUTED_SLOTS.load(Ordering::Relaxed);
        let slots = NESTED_TOTAL_SLOTS.load(Ordering::Relaxed).max(1);
        let bids = NESTED_SURV_BIDS_SUM.load(Ordering::Relaxed);
        let b_nodes = NESTED_BEAM_NODES.load(Ordering::Relaxed).max(1);
        let dup_nodes = NESTED_DUP_BOARD_NODES.load(Ordering::Relaxed);
        eprintln!(
            "=== NESTED M2 STATS [{label}] groups={} | chosen_m2_full_surv={:.1}% ({}/{}) | imputed_slots={:.1}% ({}/{}) | avg_surv_m2_bids={:.2} | dup_board_occ={:.1}% ({}/{}) ===",
            ng_tot,
            100.0 * full as f64 / ng_tot as f64,
            full,
            ng_tot,
            100.0 * imp as f64 / slots as f64,
            imp,
            slots,
            bids as f64 / ng_tot as f64,
            100.0 * dup_nodes as f64 / b_nodes as f64,
            dup_nodes,
            b_nodes,
        );
    }
    if !prof_enabled() {
        return;
    }
    let tot = PROF_TOTAL_LOCKSTEP_NS.load(Ordering::Relaxed).max(1) as f64;
    let pgen = PROF_PGEN_NS.load(Ordering::Relaxed) as f64;
    let exp = PROF_EXPAND_PRE_NS.load(Ordering::Relaxed) as f64;
    let sort = PROF_SORT_DEDUP_NS.load(Ordering::Relaxed) as f64;
    let pack = PROF_PACK_NS.load(Ordering::Relaxed) as f64;
    let ipc = PROF_IPC_WAIT_NS.load(Ordering::Relaxed) as f64;
    let st2 = PROF_STAGE2_NS.load(Ordering::Relaxed) as f64;
    let other = (tot - (pgen + exp + sort + pack + ipc + st2)).max(0.0);
    let calls = PROF_CALLS.load(Ordering::Relaxed);
    let pgen_cnt = PROF_PGEN_CNT.load(Ordering::Relaxed);
    let pre_evals = PROF_PRE_EVALS.load(Ordering::Relaxed);
    let ipc_calls = PROF_IPC_CALLS.load(Ordering::Relaxed);
    let ipc_boards = PROF_IPC_BOARDS.load(Ordering::Relaxed);
    eprintln!("=== RUST BEAM PROFILE [{label}] (thread-sum across all workers) ===");
    eprintln!(
        "  Total lockstep time : {:7.2}s | moves={} | pgen_calls={} | pre_evals={} | ipc_calls={} | resnet_boards={} (avg_batch={:.1})",
        tot / 1e9,
        calls,
        pgen_cnt,
        pre_evals,
        ipc_calls,
        ipc_boards,
        ipc_boards as f64 / ipc_calls.max(1) as f64
    );
    let row = |name: &str, ns: f64| {
        eprintln!("  {:<22}: {:7.2}s ({:5.1}%)", name, ns / 1e9, 100.0 * ns / tot);
    };
    row("1. FastPlaceGen (pgen)", pgen);
    row("2. Expand+Spawn+BC4Pre", exp);
    row("3. Sort + Dedup", sort);
    row("4. Pack ResNet recs", pack);
    row("5. IPC + GPU wait", ipc);
    row("6. Stage2 BC4 + Blend", st2);
    row("7. Root/Init/Other", other);
    let mut sum_tot = 0u64;
    let mut sum_uniq = 0u64;
    let mut ply_parts = Vec::new();
    for p in 1..12 {
        let pt = PROF_PLY_TOT[p].load(Ordering::Relaxed);
        if pt > 0 {
            let pu = PROF_PLY_UNIQ[p].load(Ordering::Relaxed);
            sum_tot += pt;
            sum_uniq += pu;
            ply_parts.push(format!("p{}={:.1}%", p, 100.0 * (pt - pu) as f64 / pt as f64));
        }
    }
    if sum_tot > 0 {
        eprintln!(
            "  Cross-world 44B dup : overall={:.1}% ({}/{} unique) | per-ply dup: {}",
            100.0 * (sum_tot - sum_uniq) as f64 / sum_tot as f64,
            sum_uniq,
            sum_tot,
            ply_parts.join(" ")
        );
    }
}

#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let k = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = (h.rotate_left(5) ^ k).wrapping_mul(0x517cc1b727220a95);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
        self.hash = h;
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.hash = (self.hash.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.hash = (self.hash.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// Legal game state context observable on screen / HUD.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GameContext {
    /// Number of bottom rows that are garbage lines (gray 'G' rows).
    /// If `None`, inferred as contiguous bottom rows with 9 cells.
    pub garbage_rows: Option<u16>,
    /// Remaining garbage lines in the Cheese Race (HUD counter, e.g. `100 - ds`).
    /// If `None`, defaults to `garbage_rows`.
    pub remaining_garbage: Option<u16>,
    /// Bitmask (bits 0..7) of pieces still remaining in the current 7-bag after visible queue.
    /// If `None`, defaults to all 7 pieces (`0x7F`).
    pub next_bag_mask: Option<u8>,
}

/// Legally tracks the 7-bag state purely from visible `(hold, queue)` observations.
#[derive(Clone, Debug)]
pub struct BagTracker {
    bag_mask: u8,
    initialized: bool,
    prev_had_hold: bool,
    prev_queue_tail: Option<Vec<Color>>,
}

impl Default for BagTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl BagTracker {
    pub fn new() -> Self {
        Self {
            bag_mask: 0x7F,
            initialized: false,
            prev_had_hold: false,
            prev_queue_tail: None,
        }
    }

    fn consume_piece(&mut self, c: Color) {
        let bit = 1u8 << color_to_idx(c);
        if (self.bag_mask & bit) == 0 {
            // Bag rolled over (or desynced); refill to full bag before consuming
            self.bag_mask = 0x7F;
        }
        self.bag_mask &= !bit;
        if self.bag_mask == 0 {
            self.bag_mask = 0x7F;
        }
    }

    /// Observe a legal `Snapshot` and return the bitmask of pieces remaining in the current bag
    /// after the visible queue.
    pub fn observe(&mut self, hold: Option<Color>, queue: &[Color]) -> u8 {
        if !self.initialized || queue.is_empty() {
            self.bag_mask = 0x7F;
            for &c in queue {
                self.consume_piece(c);
            }
            self.initialized = true;
            self.prev_had_hold = hold.is_some();
            self.prev_queue_tail = Some(queue.to_vec());
            return self.bag_mask;
        }

        // Normally 1 new piece appears at the end of `queue` after each hard drop.
        // If hold transitioned from None -> Some, an extra piece was drawn from `queue` during hold.
        let newly_drawn = if !self.prev_had_hold && hold.is_some() && queue.len() >= 2 {
            2
        } else {
            1
        };

        let start = queue.len().saturating_sub(newly_drawn);
        for &c in &queue[start..] {
            self.consume_piece(c);
        }
        self.prev_had_hold = hold.is_some();
        self.prev_queue_tail = Some(queue.to_vec());
        self.bag_mask
    }
}

#[derive(Clone, Debug)]
pub struct BeamConfig {
    pub beam_width: usize,
    pub max_per_root: usize,
    pub rollout_top_k: usize,
    pub rollout_horizon: usize,
    pub rollout_samples: usize,
    pub rerank_roots: usize,
    pub rerank_margin: i64,
    pub rollout_spawn_g0: bool,
    pub endgame_wide: bool,
    pub pimc_worlds: usize,
    pub pimc_horizon: usize,
    pub pimc_roots: usize,
    pub pimc_width: usize,
    pub pimc_margin: i64,
    pub pimc_spawn: bool,
    pub pimc_weight_pct: i64,
    pub progressive_mpr: bool,
    pub stratify_rem_g: bool,
    pub pimc_seed_leaves: usize,
    pub simulate_cheese_spawn: bool,
    pub no_g_credit: i64,
    pub root_pimc_worlds: usize,
    pub root_pimc_horizon: usize,
    pub root_pimc_roots: usize,
    pub root_pimc_width: usize,
    pub root_pimc_margin: i64,
    pub root_pimc_weight_pct: i64,
    pub root_pimc_steady_g4: bool,
    pub bag_det_extend: bool,
    pub fog_spawn: bool,
    pub endgame_solver: bool,
    pub rollout_per_root: usize,
    pub weights: EvalWeights,
    pub value_model: Option<Arc<LearnedValueModel>>,
    pub spatial_model: Option<Arc<SpatialValueModel>>,
    pub spatial_model_2: Option<Arc<SpatialValueModel>>,
    pub value_fast_micro: i64,
    pub spatial_rerank_only: bool,
    pub anneal_mid_pen: i64,
    pub root_top_k_mean: usize,
    pub root_pimc_prescreen_worlds: usize,
    pub root_pimc_fine_roots: usize,
    pub root_pimc_cvar_pct: i64,
    pub spatial_fast_ew_internal: bool,
    pub spatial_no_pe_internal: bool,
    pub root_pimc_ds_target: usize,
    pub root_pimc_nc_steps: usize,
    pub nds_pen: i64,
    pub stage1_weights: Option<EvalWeights>,
    pub root_pimc_d2_top_k: usize,
    pub root_pimc_opaque_after_d: usize,
    /// Optional 1-ply pre-spawn BC-4 prior weight in percent (`0` = disabled, bit-identical default).
    /// Adds `(root_step1_prior_pct * (V_1ply(a) - min_k V_1ply)) / 100` to `pimc_scores[a]` (exact x100 scale).
    pub root_step1_prior_pct: i64,
    /// Optional 2-stage Linear->MLP internal beam rerank inside `root_pimc_eval_world` (`0` = disabled).
    /// When `> 0`, scores all children with BC-4's linear head, deduplicates top `rerank_k`, then
    /// evaluates FULL MLP only on those `rerank_k` unique boards before truncating to `width`.
    pub root_pimc_mlp_rerank_k: usize,
    /// Optional Unix socket path to `scripts/resnet_eval_server.py` for 2D Ordered Next-5 ResNet
    /// batch reranking inside `root_pimc_eval_world`'s 2-stage rerank slot (`None` = disabled).
    pub resnet_sock: Option<String>,
    /// Blend weight in percent (`0..=100`, `0` = disabled).
    /// When `resnet_is_residual == false`: exact convex blend `((100 - w) * BC4 + w * ResNet) / 100`.
    /// When `resnet_is_residual == true`: `BC4 + (w * delta) / 100`.
    pub resnet_blend_pct: i64,
    /// If true, treat ResNet `val` output as a bounded residual `delta` added to BC-4 instead of
    /// an absolute value convex-blended with BC-4.
    pub resnet_is_residual: bool,
    /// If true, zero out 1-ply `(lines, ds)` transition fields when packing boards for ResNet
    /// (for pure post-spawn Markov state value models trained with `bfds_mix3_post`).
    pub resnet_no_trans: bool,
    /// Optional 1-ply pre-spawn ResNet root-proposal rescue (`0` = disabled).
    /// When `> 0`, scores all ~45 legal root placements with 1 tiny GPU batch and ensures
    /// the top `resnet_root_propose` ResNet moves enter `active_roots` for 8-ply CRN-PIMC
    /// even if Stage-1 BC-4 pruned them.
    pub resnet_root_propose: usize,
    /// Optional separate linear pre-filter model for Stage-2A inside `root_pimc_eval_all_lockstep_resnet`
    /// (`None` = use `spatial_model`, bit-identical default).
    pub prefilter_model: Option<Arc<SpatialValueModel>>,
    /// If true, when `is_endgame_exact` finds no <=7-piece exact clear (`best_goal.is_none()`),
    /// do NOT skip Stage-4 8-ply ResNet PIMC (fixes pure-BC4 fallback on `unsp==0, rem_g=5..9`).
    pub pimc_endgame: bool,
    /// Optional Nested Legal Expectimax group count (`0` = disabled, bit-identical default).
    /// When `G > 0` divides `root_pimc_worlds` (`W = G * M`), each outer group `g` is stratified
    /// independently over `(q[6], first_hole)` and its `M` inner worlds share only the exact
    /// legally revealed `(q[6], spawn_0(root_fp))` after step 0, enforcing a shared ply-2 decision
    /// `m_2` with conservative heuristic missing-branch penalty (`worst_beam_sc[u] + 50`) to
    /// mitigate survivorship bias (plies >= 3 remain independent).
    pub root_pimc_nested_groups: usize,
    /// Control-group flag: when true alongside `root_pimc_nested_groups > 0`, keeps the exact
    /// same G x M nested world sampling (`world_qs`, `slot_holes`) but disables ply-2 sync
    /// pruning and shared `m_2` aggregation (isolating sampling structure vs shared decision).
    pub root_pimc_nested_no_share: bool,
}

impl Default for BeamConfig {
    fn default() -> Self {
        Self {
            beam_width: 240,
            max_per_root: 48,
            rollout_top_k: 24,
            rollout_horizon: 0,
            rollout_samples: 1,
            rerank_roots: 0,
            rerank_margin: 900,
            rollout_spawn_g0: false,
            endgame_wide: false,
            pimc_worlds: 0,
            pimc_horizon: 0,
            pimc_roots: 4,
            pimc_width: 12,
            pimc_margin: 700,
            pimc_weight_pct: 67,
            pimc_spawn: false,
            progressive_mpr: false,
            stratify_rem_g: false,
            pimc_seed_leaves: 3,
            simulate_cheese_spawn: false,
            no_g_credit: 0,
            root_pimc_worlds: 0,
            root_pimc_horizon: 0,
            root_pimc_roots: 6,
            root_pimc_width: 8,
            root_pimc_margin: 1200,
            root_pimc_weight_pct: 100,
            root_pimc_steady_g4: false,
            bag_det_extend: false,
            fog_spawn: false,
            endgame_solver: false,
            rollout_per_root: 1,
            weights: EvalWeights::default(),
            value_model: None,
            spatial_model: None,
            spatial_model_2: None,
            value_fast_micro: 0,
            spatial_rerank_only: false,
            anneal_mid_pen: 0,
            root_top_k_mean: 1,
            root_pimc_prescreen_worlds: 0,
            root_pimc_fine_roots: 8,
            root_pimc_cvar_pct: 0,
            spatial_fast_ew_internal: false,
            spatial_no_pe_internal: false,
            root_pimc_ds_target: 0,
            root_pimc_nc_steps: 0,
            nds_pen: 0,
            stage1_weights: None,
            root_pimc_d2_top_k: 0,
            root_pimc_opaque_after_d: 0,
            root_step1_prior_pct: 0,
            root_pimc_mlp_rerank_k: 0,
            resnet_sock: None,
            resnet_blend_pct: 0,
            resnet_is_residual: false,
            resnet_no_trans: false,
            resnet_root_propose: 0,
            prefilter_model: None,
            pimc_endgame: false,
            root_pimc_nested_groups: 0,
            root_pimc_nested_no_share: false,
        }
    }
}

#[derive(Clone, Copy)]
struct BeamNode {
    board: FastBoard,
    held: Option<u8>,
    q_cursor: u8,
    rem_garbage: u16,
    nds_used: u16,
    no_g_moves: u8,
    first_idx: u16,
    score: i64,
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct DedupKey {
    board: FastBoard,
    held: Option<u8>,
    rem_garbage: u16,
}

pub struct BeamResult {
    pub best_place: FastPlace,
    pub inputs: Vec<Input>,
    pub rating: i64,
    pub nodes_evaluated: usize,
}

pub struct BeamSearcher {
    fst: FastShapeTable,
    pgen: FastPlaceGen,
    ffind: FinesseFinder,
    cur_beam: Vec<BeamNode>,
    children: Vec<BeamNode>,
    root_places: Vec<FastPlace>,
    unique_root_idxs: Vec<(u16, i64)>,
    tmp_places: Vec<FastPlace>,
    roll_places: Vec<FastPlace>,
    seen: HashSet<DedupKey, FxBuildHasher>,
    root_counts: Vec<usize>,
    per_root_rolled: HashMap<u16, usize, FxBuildHasher>,
    best_per_root: HashMap<u16, i64, FxBuildHasher>,
    best_leaf_idx: HashMap<u16, usize, FxBuildHasher>,
    pimc_beam: Vec<BeamNode>,
    pimc_next: Vec<BeamNode>,
    pimc_seen: HashSet<DedupKey, FxBuildHasher>,
    pimc_seen_nested: HashSet<(DedupKey, u8), FxBuildHasher>,
    last_top: Vec<(char, i16, i16, u8, bool, i64)>,
    last_top_leaves: Vec<(u16, u16, i64, u8, u8)>,
    last_pimc_reranked: Vec<(FastPlace, i64)>,
    last_q: [u8; 16],
    last_q_len: usize,
    last_bag_mask: u8,
    #[cfg(unix)]
    resnet_stream: Option<std::os::unix::net::UnixStream>,
    resnet_pack: Vec<u8>,
    resnet_uniq_pack: Vec<u8>,
    resnet_dedup_map: HashMap<[u8; 44], u32, FxBuildHasher>,
    resnet_dedup_idx: Vec<u32>,
    resnet_req: Vec<u8>,
    resnet_resp: Vec<u8>,
}

impl BeamSearcher {
    pub fn new(shtb: &ShapeTable) -> Self {
        Self {
            fst: FastShapeTable::from_shape_table(shtb),
            pgen: FastPlaceGen::new(),
            ffind: FinesseFinder::new(),
            cur_beam: Vec::with_capacity(512),
            children: Vec::with_capacity(16384),
            root_places: Vec::with_capacity(64),
            unique_root_idxs: Vec::with_capacity(64),
            tmp_places: Vec::with_capacity(64),
            roll_places: Vec::with_capacity(64),
            seen: HashSet::with_capacity_and_hasher(16384, FxBuildHasher::default()),
            root_counts: Vec::with_capacity(64),
            per_root_rolled: HashMap::with_capacity_and_hasher(64, FxBuildHasher::default()),
            best_per_root: HashMap::with_capacity_and_hasher(64, FxBuildHasher::default()),
            best_leaf_idx: HashMap::with_capacity_and_hasher(64, FxBuildHasher::default()),
            pimc_beam: Vec::with_capacity(64),
            pimc_next: Vec::with_capacity(512),
            pimc_seen: HashSet::with_capacity_and_hasher(512, FxBuildHasher::default()),
            pimc_seen_nested: HashSet::with_capacity_and_hasher(512, FxBuildHasher::default()),
            last_top: Vec::with_capacity(16),
            last_top_leaves: Vec::with_capacity(16),
            last_pimc_reranked: Vec::with_capacity(16),
            last_q: [0u8; 16],
            last_q_len: 0,
            last_bag_mask: 0x7F,
            #[cfg(unix)]
            resnet_stream: None,
            resnet_pack: Vec::new(),
            resnet_uniq_pack: Vec::new(),
            resnet_dedup_map: HashMap::with_capacity_and_hasher(8192, FxBuildHasher::default()),
            resnet_dedup_idx: Vec::with_capacity(12288),
            resnet_req: Vec::new(),
            resnet_resp: Vec::new(),
        }
    }

    #[inline]
    fn pack_resnet_rec(
        out: &mut Vec<u8>,
        b: &FastBoard,
        rem_g: u16,
        held: Option<u8>,
        next5: [u8; 5],
        bag_mask: u8,
        lines: u8,
        ds_d: u8,
    ) {
        let mut rec = [0u8; 44];
        for r in 0..16 {
            let le = (b.data[r] & 0x3FF).to_le_bytes();
            rec[2 * r] = le[0];
            rec[2 * r + 1] = le[1];
        }
        rec[32] = b.rows;
        rec[33] = b.garbage_rows;
        rec[34] = rem_g.min(255) as u8;
        rec[35] = held.unwrap_or(7);
        rec[36..41].copy_from_slice(&next5);
        rec[41] = bag_mask;
        rec[42] = lines;
        rec[43] = ds_d;
        out.extend_from_slice(&rec);
    }

    #[cfg(unix)]
    fn eval_resnet_packed(&mut self, sock_path: &str) -> Vec<(f32, f32)> {
        use std::convert::TryInto;
        use std::io::{Read, Write};
        let n = self.resnet_pack.len() / 44;
        if n == 0 {
            return Vec::new();
        }
        if self.resnet_stream.is_none() {
            let s = std::os::unix::net::UnixStream::connect(sock_path)
                .unwrap_or_else(|e| panic!("BeamSearcher: connect resnet sock {}: {}", sock_path, e));
            self.resnet_stream = Some(s);
        }
        self.resnet_req.clear();
        self.resnet_req.extend_from_slice(&(n as u32).to_le_bytes());
        self.resnet_req.extend_from_slice(&self.resnet_pack);
        let stream = self.resnet_stream.as_mut().unwrap();
        stream.write_all(&self.resnet_req).expect("resnet socket write failed");
        self.resnet_resp.resize(n * 8, 0);
        stream.read_exact(&mut self.resnet_resp).expect("resnet socket read failed");
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let off = i * 8;
            let logit = f32::from_le_bytes(self.resnet_resp[off..off + 4].try_into().unwrap());
            let val = f32::from_le_bytes(self.resnet_resp[off + 4..off + 8].try_into().unwrap());
            out.push((logit, val));
        }
        out
    }

    #[cfg(not(unix))]
    fn eval_resnet_packed(&mut self, _sock_path: &str) -> Vec<(f32, f32)> {
        panic!("resnet_sock is only supported on unix targets");
    }

    pub fn last_top_candidates(&self) -> &[(char, i16, i16, u8, bool, i64)] {
        &self.last_top
    }

    pub fn last_top_leaf_info(&self) -> &[(u16, u16, i64, u8, u8)] {
        &self.last_top_leaves
    }

    /// Returns ONLY the root candidates actually evaluated by `root_pimc` in the last search,
    /// paired with their raw unshifted `pimc_scores` (no Stage-1 `rest_list` mixing).
    pub fn last_pimc_reranked(&self) -> &[(FastPlace, i64)] {
        &self.last_pimc_reranked
    }

    pub fn last_stage1_candidates(&self) -> Vec<(FastPlace, i64)> {
        let mut out: Vec<(FastPlace, i64)> = self
            .best_per_root
            .iter()
            .filter_map(|(&idx, &sc)| {
                self.root_places.get(idx as usize).map(|&fp| (fp, sc))
            })
            .collect();
        out.sort_unstable_by_key(|&(_, sc)| sc);
        out
    }

    pub fn diverse_beam_leaves(&self, max_siblings: usize) -> Vec<(FastBoard, Option<u8>, u16, u8)> {
        let mut out = Vec::with_capacity(max_siblings);
        let mut used_roots: Vec<u16> = Vec::with_capacity(max_siblings);
        for node in &self.cur_beam {
            if out.len() >= max_siblings {
                break;
            }
            if node.rem_garbage == 0 || used_roots.contains(&node.first_idx) {
                continue;
            }
            used_roots.push(node.first_idx);
            let hc = Self::hand_piece(node.held, node.q_cursor as usize, &self.last_q[..self.last_q_len]);
            out.push((node.board, hc, node.rem_garbage, self.last_bag_mask));
        }
        if out.len() < max_siblings {
            for node in self.cur_beam.iter().step_by(5) {
                if out.len() >= max_siblings {
                    break;
                }
                if node.rem_garbage == 0 {
                    continue;
                }
                let hc = Self::hand_piece(node.held, node.q_cursor as usize, &self.last_q[..self.last_q_len]);
                if !out.iter().any(|x| x.0 == node.board && x.1 == hc && x.2 == node.rem_garbage) {
                    out.push((node.board, hc, node.rem_garbage, self.last_bag_mask));
                }
            }
        }
        out
    }

    pub fn search(
        &mut self,
        shtb: &ShapeTable,
        snapshot: &Snapshot,
        ctx: GameContext,
        cfg: &BeamConfig,
    ) -> Option<BeamResult> {
        self.last_pimc_reranked.clear();
        let garbage_rows = ctx
            .garbage_rows
            .unwrap_or_else(|| FastBoard::infer_garbage_rows(&snapshot.matrix));
        let root_board = FastBoard::from_basic_matrix(&snapshot.matrix, garbage_rows);
        let rem_g0 = ctx
            .remaining_garbage
            .unwrap_or(garbage_rows)
            .max(garbage_rows);
        let is_endgame_exact = cfg.endgame_solver && rem_g0 > 0 && rem_g0 == garbage_rows && rem_g0 <= 9;
        let is_pure_endgame =
            is_endgame_exact || (cfg.endgame_wide && rem_g0 <= 9 && rem_g0 == garbage_rows);
        let eff_beam_width = if is_endgame_exact {
            cfg.beam_width.max(360)
        } else if is_pure_endgame {
            cfg.beam_width.max(300)
        } else {
            cfg.beam_width
        };
        let eff_max_per_root = if is_endgame_exact {
            cfg.max_per_root.max(80)
        } else if is_pure_endgame {
            cfg.max_per_root.max(60)
        } else {
            cfg.max_per_root
        };
        let mut bag_mask = match ctx.next_bag_mask {
            Some(m) if m != 0 => m,
            _ => 0x7F,
        };

        let hold0 = snapshot.hold.map(|c| color_to_idx(c) as u8);
        let mut q = [0u8; 16];
        let mut q_len = snapshot.queue.len().min(16);
        for (i, &c) in snapshot.queue.iter().take(q_len).enumerate() {
            q[i] = color_to_idx(c) as u8;
        }
        // Legal 7-bag deterministic extension: when only 1 piece remains in the bag after the visible queue,
        // the next piece is 100% uniquely determined!
        if cfg.bag_det_extend && q_len < 16 && bag_mask.count_ones() == 1 {
            q[q_len] = bag_mask.trailing_zeros() as u8;
            q_len += 1;
            bag_mask = 0x7F;
        }
        self.last_q = q;
        self.last_q_len = q_len;
        self.last_bag_mask = bag_mask;
        let total_known = q_len + usize::from(hold0.is_some());
        if total_known == 0 {
            return None;
        }
        // Stop main beam with 1 known piece left in hand so 7-bag rollout can test it with piece #7,
        // unless there is only 1 piece total or we are in exact endgame solver mode.
        let target_depth = if is_endgame_exact {
            total_known.max(1)
        } else if total_known > 1 {
            total_known - 1
        } else {
            1
        };

        // Generate root moves
        let cur0 = if q_len > 0 { Some(q[0]) } else { None };
        let alt0 = if hold0.is_some() {
            hold0
        } else if q_len > 1 {
            Some(q[1])
        } else {
            None
        };
        self.pgen
            .generate_for_state(&self.fst, &root_board, cur0, alt0, &mut self.root_places);
        if self.root_places.is_empty() {
            return None;
        }

        let mut crn_seed: u64 = 0x9E3779B97F4A7C15u64
            ^ (rem_g0 as u64).wrapping_mul(0xBF58476D1CE4E5B9)
            ^ ((bag_mask as u64) << 16);
        for r in 0..(root_board.rows as usize) {
            crn_seed = crn_seed.rotate_left(7) ^ (root_board.data[r] as u64);
        }

        if is_endgame_exact {
            if let Some(res) = self.solve_endgame_ds(
                shtb,
                snapshot,
                &root_board,
                rem_g0,
                hold0,
                &q[..q_len],
                bag_mask,
                crn_seed,
                cfg,
            ) {
                return Some(res);
            }
        }

        let mut nodes_evaluated = 0usize;
        let mut best_goal: Option<(usize, u16, i64)> = None; // (depth, root_idx, rating)

        self.cur_beam.clear();
        self.unique_root_idxs.clear();
        self.seen.clear();

        let beam_spawn_rng = crn_seed ^ 0x94D049BB133111EB;

        for (idx, &fp) in self.root_places.iter().enumerate() {
            let mut b = root_board;
            let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (lines, ds, _) = b.place_and_sift(orient, fp.norm_i, fp.norm_j);
            let rem_g = rem_g0.saturating_sub(ds as u16);
            if !is_endgame_exact && rem_g > 0 {
                if cfg.fog_spawn {
                    if !b.spawn_fog_rows(rem_g, lines) {
                        continue;
                    }
                } else if cfg.simulate_cheese_spawn {
                    let mut r_local = beam_spawn_rng;
                    if !b.spawn_cheese_rows(rem_g, lines, &mut r_local) {
                        continue;
                    }
                }
            }

            let (held, q_cursor) = if hold0.is_some() {
                if fp.did_hold {
                    (cur0, if cur0.is_some() { 1 } else { 0 })
                } else {
                    (hold0, 1)
                }
            } else if fp.did_hold {
                (cur0, 2)
            } else {
                (None, 1)
            };

            if rem_g == 0 && b.rows < 20 {
                let res_cells: i64 = (0..b.rows as usize)
                    .map(|r| (b.data[r] & 0x3FF).count_ones() as i64)
                    .sum();
                let g_rating = -30_000_000 + 200 + res_cells;
                if best_goal.map_or(true, |(_, _, r)| g_rating < r) {
                    best_goal = Some((1, idx as u16, g_rating));
                }
            }

            let nds0 = lines.saturating_sub(ds) as u16;
            let no_g_inc = u8::from(root_board.garbage_rows == 0 && rem_g0 > 0);
            let in_hand = Self::hand_piece(held, q_cursor, &q[..q_len]);
            let avail = Self::avail_mask_from_q(held, q_cursor, &q[..q_len], bag_mask);
            let mut sc = Self::eval_state_s1(&b, rem_g, in_hand, avail, cfg)
                + (nds0 as i64) * cfg.nds_pen
                - cfg.no_g_credit * (no_g_inc as i64);
            if cfg.anneal_mid_pen > 0 && !is_endgame_exact && target_depth > 1 {
                sc += (rem_g0.saturating_sub(rem_g) as i64) * cfg.anneal_mid_pen;
            }
            nodes_evaluated += 1;

            let key = DedupKey {
                board: b,
                held,
                rem_garbage: rem_g,
            };
            if self.seen.insert(key) {
                self.unique_root_idxs.push((idx as u16, sc));
                self.cur_beam.push(BeamNode {
                    board: b,
                    held,
                    q_cursor: q_cursor as u8,
                    rem_garbage: rem_g,
                    nds_used: nds0,
                    no_g_moves: no_g_inc,
                    first_idx: idx as u16,
                    score: sc,
                });
            }
        }

        // Expand depths 2 ..= target_depth
        if !(is_endgame_exact && best_goal.is_some()) {
        for depth in 2..=target_depth {
            self.children.clear();
            let mid_pen = if cfg.anneal_mid_pen > 0 && !is_endgame_exact && depth < target_depth {
                (cfg.anneal_mid_pen * ((target_depth - depth) as i64)) / (target_depth as i64)
            } else {
                0
            };
            let depth_rng_base =
                beam_spawn_rng.wrapping_add((depth as u64).wrapping_mul(0x517CC1B727220A95));
            for node_idx in 0..self.cur_beam.len() {
                let node = self.cur_beam[node_idx];
                if node.rem_garbage == 0 {
                    continue;
                }
                let qc = node.q_cursor as usize;
                let (c_nh, c_h) = if node.held.is_some() {
                    let c1 = if qc < q_len { Some(q[qc]) } else { None };
                    (c1, node.held)
                } else {
                    let c1 = if qc < q_len { Some(q[qc]) } else { None };
                    let c2 = if qc + 1 < q_len { Some(q[qc + 1]) } else { None };
                    (c1, c2)
                };

                self.pgen
                    .generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);

                let no_g_inc = u8::from(node.board.garbage_rows == 0 && node.rem_garbage > 0);
                let ng = node.no_g_moves.saturating_add(no_g_inc);

                for &fp in &self.tmp_places {
                    let mut b = node.board;
                    let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (lines, ds, _) = b.place_and_sift(orient, fp.norm_i, fp.norm_j);
                    let rem_g = node.rem_garbage.saturating_sub(ds as u16);
                    let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);
                    if !is_endgame_exact && rem_g > 0 {
                        if cfg.fog_spawn {
                            if !b.spawn_fog_rows(rem_g, lines) {
                                continue;
                            }
                        } else if cfg.simulate_cheese_spawn {
                            let mut r_local = depth_rng_base;
                            if !b.spawn_cheese_rows(rem_g, lines, &mut r_local) {
                                continue;
                            }
                        }
                    }

                    let (held, next_qc) = if node.held.is_some() {
                        if fp.did_hold {
                            (c_nh, if c_nh.is_some() { qc + 1 } else { qc })
                        } else {
                            (node.held, qc + 1)
                        }
                    } else if fp.did_hold {
                        (c_nh, qc + 2)
                    } else {
                        (None, qc + 1)
                    };

                    if rem_g == 0 && b.rows < 20 {
                        let res_cells: i64 = (0..b.rows as usize)
                            .map(|r| (b.data[r] & 0x3FF).count_ones() as i64)
                            .sum();
                        let g_rating = -30_000_000 + (depth as i64) * 200 + res_cells;
                        if best_goal.map_or(true, |(_, _, r)| g_rating < r) {
                            best_goal = Some((depth, node.first_idx, g_rating));
                        }
                    }

                    let in_hand = Self::hand_piece(held, next_qc, &q[..q_len]);
                    let avail = Self::avail_mask_from_q(held, next_qc, &q[..q_len], bag_mask);
                    let mut sc = Self::eval_state_s1(&b, rem_g, in_hand, avail, cfg)
                        + (nds_new as i64) * cfg.nds_pen
                        - cfg.no_g_credit * (ng as i64);
                    if mid_pen > 0 {
                        sc += (rem_g0.saturating_sub(rem_g) as i64) * mid_pen;
                    }
                    nodes_evaluated += 1;

                    self.children.push(BeamNode {
                        board: b,
                        held,
                        q_cursor: next_qc as u8,
                        rem_garbage: rem_g,
                        nds_used: nds_new,
                        no_g_moves: ng,
                        first_idx: node.first_idx,
                        score: sc,
                    });
                }
            }

            if self.children.is_empty() {
                break;
            }

            // Sort children by ascending score (best first)
            self.children.sort_unstable_by_key(|n| (n.score, n.first_idx));

            // Select next beam with deduplication and per-root diversity cap
            let step_mpr = if cfg.progressive_mpr && !is_pure_endgame {
                ((eff_max_per_root * depth) / target_depth.max(1)).max(4).min(eff_max_per_root)
            } else {
                eff_max_per_root
            };
            self.cur_beam.clear();
            self.seen.clear();
            self.root_counts.clear();
            self.root_counts.resize(self.root_places.len(), 0);

            if cfg.stratify_rem_g && !is_pure_endgame {
                let mut g_counts = [0usize; 16];
                let bucket_cap = (eff_beam_width / 4).max(12);
                let strat_total_cap = (eff_beam_width * 3) / 4;
                for i in 0..self.children.len() {
                    if self.cur_beam.len() >= strat_total_cap {
                        break;
                    }
                    let ch = self.children[i];
                    let b_idx = rem_g0.saturating_sub(ch.rem_garbage).min(15) as usize;
                    if g_counts[b_idx] >= bucket_cap
                        || self.root_counts[ch.first_idx as usize] >= step_mpr
                    {
                        continue;
                    }
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.rem_garbage,
                    };
                    if self.seen.insert(key) {
                        g_counts[b_idx] += 1;
                        self.root_counts[ch.first_idx as usize] += 1;
                        self.cur_beam.push(ch);
                    }
                }
            }

            for i in 0..self.children.len() {
                if self.cur_beam.len() >= eff_beam_width {
                    break;
                }
                let ch = self.children[i];
                if self.root_counts[ch.first_idx as usize] >= step_mpr {
                    continue;
                }
                let key = DedupKey {
                    board: ch.board,
                    held: ch.held,
                    rem_garbage: ch.rem_garbage,
                };
                if self.seen.insert(key) {
                    self.root_counts[ch.first_idx as usize] += 1;
                    self.cur_beam.push(ch);
                }
            }

            // Fill remaining beam slots if diversity cap left space
            if self.cur_beam.len() < eff_beam_width {
                for i in 0..self.children.len() {
                    if self.cur_beam.len() >= eff_beam_width {
                        break;
                    }
                    let ch = self.children[i];
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.rem_garbage,
                    };
                    if self.seen.insert(key) {
                        self.cur_beam.push(ch);
                    }
                }
            }

            if cfg.stratify_rem_g && !is_pure_endgame {
                self.cur_beam.sort_unstable_by_key(|n| (n.score, n.first_idx));
            }

            if is_endgame_exact && best_goal.is_some() {
                break;
            }
        }
        }

        // Also check deterministic final-piece goal if near endgame (e.g. <= 4 garbage lines left)
        if rem_g0 <= (total_known as u16) + 1 && best_goal.is_none() {
            for i in 0..self.cur_beam.len() {
                let node = self.cur_beam[i];
                if node.rem_garbage == 0 || node.rem_garbage > 1 {
                    continue;
                }
                if let Some(hand_c) = Self::hand_piece(node.held, node.q_cursor as usize, &q[..q_len])
                {
                    self.pgen.generate_for_state(
                        &self.fst,
                        &node.board,
                        Some(hand_c),
                        None,
                        &mut self.tmp_places,
                    );
                    for &fp in &self.tmp_places {
                        let mut b = node.board;
                        let orient =
                            &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (_, ds, _) = b.place_and_sift(orient, fp.norm_i, fp.norm_j);
                        if node.rem_garbage.saturating_sub(ds as u16) == 0 && b.rows < 20 {
                            let res_cells: i64 = (0..b.rows as usize)
                                .map(|r| (b.data[r] & 0x3FF).count_ones() as i64)
                                .sum();
                            let g_rating = -30_000_000
                                + ((target_depth + 1) as i64) * 200
                                + res_cells;
                            if best_goal.map_or(true, |(_, _, r)| g_rating < r) {
                                best_goal = Some((target_depth + 1, node.first_idx, g_rating));
                            }
                        }
                    }
                }
            }
        }

        self.best_per_root.clear();
        self.best_leaf_idx.clear();

        if !self.cur_beam.is_empty() && total_known > 1 && best_goal.is_none() && (is_endgame_exact || cfg.rollout_top_k > 0) {
            // Stage 1: 1-ply 7-bag rollout on top K leaves AND best `rollout_per_root` leaves per root
            // (If rerank_roots > 0, defer deep rollout_horizon to Stage 2 top roots)
            let s1_horizon = if cfg.rerank_roots > 0 { 0 } else { cfg.rollout_horizon };
            let max_per_root = if is_endgame_exact {
                1
            } else {
                cfg.rollout_per_root.max(1)
            };
            let eff_roll_top_k = if is_endgame_exact {
                cfg.rollout_top_k.max(12)
            } else {
                cfg.rollout_top_k
            };
            self.per_root_rolled.clear();

            for i in 0..self.cur_beam.len() {
                let node = self.cur_beam[i];
                let rolled_cnt = self.per_root_rolled.get(&node.first_idx).copied().unwrap_or(0);
                if is_endgame_exact && rolled_cnt == 0 && self.per_root_rolled.len() >= 12 {
                    self.best_per_root.entry(node.first_idx).or_insert(-20_000_000 + 100_000 + node.score.clamp(-20_000, 20_000));
                    self.best_leaf_idx.entry(node.first_idx).or_insert(i);
                    continue;
                }
                let need_for_root = rolled_cnt < max_per_root;
                if i >= eff_roll_top_k && !need_for_root {
                    continue;
                }

                let hand_c = Self::hand_piece(node.held, node.q_cursor as usize, &q[..q_len]);
                let sc = if is_endgame_exact {
                    let end_h = (node.rem_garbage as usize + 5).clamp(10, 14);
                    let (r_sc, evals) = self.endgame_rollout_crn(
                        node.board,
                        hand_c,
                        node.rem_garbage,
                        bag_mask,
                        crn_seed,
                        end_h,
                        cfg,
                    );
                    nodes_evaluated += evals;
                    r_sc
                } else if let Some(hc) = hand_c {
                    let (r_sc, evals) = self.rollout_7bag(
                        node.board,
                        hc,
                        node.rem_garbage,
                        node.no_g_moves,
                        bag_mask,
                        crn_seed,
                        s1_horizon,
                        cfg,
                    );
                    nodes_evaluated += evals;
                    r_sc + (node.nds_used as i64) * cfg.nds_pen
                } else {
                    node.score
                };

                *self.per_root_rolled.entry(node.first_idx).or_insert(0) += 1;

                let entry = self.best_per_root.entry(node.first_idx).or_insert(i64::MAX);
                if sc < *entry {
                    *entry = sc;
                    self.best_leaf_idx.insert(node.first_idx, i);
                }
            }
        } else if cfg.root_top_k_mean > 1 && !self.cur_beam.is_empty() && best_goal.is_none() {
            let k_mean = cfg.root_top_k_mean;
            let mut sums: HashMap<u16, i64, FxBuildHasher> =
                HashMap::with_capacity_and_hasher(self.root_places.len(), FxBuildHasher::default());
            let mut cnts: HashMap<u16, usize, FxBuildHasher> =
                HashMap::with_capacity_and_hasher(self.root_places.len(), FxBuildHasher::default());
            let mut min_sc: HashMap<u16, i64, FxBuildHasher> =
                HashMap::with_capacity_and_hasher(self.root_places.len(), FxBuildHasher::default());
            for (i, &node) in self.cur_beam.iter().enumerate() {
                let ri = node.first_idx;
                let c = cnts.entry(ri).or_insert(0);
                if *c < k_mean {
                    let leaf_sc = if cfg.spatial_rerank_only && cfg.spatial_model.is_some() {
                        let hc = Self::hand_piece(node.held, node.q_cursor as usize, &q[..q_len]);
                        let av = Self::avail_mask_from_q(node.held, node.q_cursor as usize, &q[..q_len], bag_mask);
                        nodes_evaluated += 1;
                        (node.nds_used as i64) * cfg.nds_pen
                            + Self::eval_leaf_state(&node.board, node.rem_garbage, hc, av, cfg)
                            - cfg.no_g_credit * (node.no_g_moves as i64)
                    } else {
                        node.score
                    };
                    let mn = min_sc.entry(ri).or_insert(i64::MAX);
                    if leaf_sc < *mn {
                        *mn = leaf_sc;
                        self.best_leaf_idx.insert(ri, i);
                    }
                    *sums.entry(ri).or_insert(0) += leaf_sc;
                    *c += 1;
                }
            }
            for (ri, sum) in sums {
                let cnt = cnts[&ri];
                let mn = min_sc[&ri];
                let padded = sum + ((k_mean - cnt) as i64) * (mn + 35);
                self.best_per_root.insert(ri, padded / (k_mean as i64));
            }
        } else {
            for (i, &node) in self.cur_beam.iter().enumerate() {
                let sc = if cfg.spatial_rerank_only && cfg.spatial_model.is_some() {
                    let hc = Self::hand_piece(node.held, node.q_cursor as usize, &q[..q_len]);
                    let av = Self::avail_mask_from_q(node.held, node.q_cursor as usize, &q[..q_len], bag_mask);
                    nodes_evaluated += 1;
                    (node.nds_used as i64) * cfg.nds_pen
                        + Self::eval_leaf_state(&node.board, node.rem_garbage, hc, av, cfg)
                        - cfg.no_g_credit * (node.no_g_moves as i64)
                } else {
                    node.score
                };
                let entry = self.best_per_root.entry(node.first_idx).or_insert(i64::MAX);
                if sc < *entry {
                    *entry = sc;
                    self.best_leaf_idx.insert(node.first_idx, i);
                }
            }
        }
        if let Some((_, root_idx, g_rating)) = best_goal {
            let entry = self.best_per_root.entry(root_idx).or_insert(i64::MAX);
            if g_rating < *entry {
                *entry = g_rating;
            }
        }

        // Sort candidate root moves by best rating and verify finesse reachability
        let mut candidates: Vec<(u16, i64)> = self.best_per_root.iter().map(|(&k, &v)| (k, v)).collect();
        candidates.sort_unstable_by_key(|&(idx, r)| (r, idx));

        // Stage 2: Deep CRN multi-ply rollout reranking on close top roots
        if cfg.rerank_roots > 0
            && cfg.rollout_horizon > 0
            && total_known > 1
            && best_goal.is_none()
            && !is_endgame_exact
            && candidates.len() > 1
        {
            let best_s1 = candidates[0].1;
            let k_limit = cfg.rerank_roots.min(candidates.len());
            let mut reranked: Vec<(usize, i64)> = Vec::with_capacity(k_limit);
            for (ci, &(root_idx, s1_sc)) in candidates.iter().take(k_limit).enumerate() {
                if ci > 0 && s1_sc - best_s1 > cfg.rerank_margin {
                    break;
                }
                if let Some(&leaf_i) = self.best_leaf_idx.get(&root_idx) {
                    let node = self.cur_beam[leaf_i];
                    if let Some(hc) = Self::hand_piece(node.held, node.q_cursor as usize, &q[..q_len]) {
                        let (deep_sc, evals) = self.rollout_7bag(
                            node.board,
                            hc,
                            node.rem_garbage,
                            node.no_g_moves,
                            bag_mask,
                            crn_seed,
                            cfg.rollout_horizon,
                            cfg,
                        );
                        nodes_evaluated += evals;
                        reranked.push((ci, deep_sc));
                    }
                }
            }
            if reranked.len() > 1 {
                let top_deep_min = reranked.iter().map(|x| x.1).min().unwrap_or(0);
                // Re-order only the reranked prefix while keeping scores comparable to Stage 1
                let shift = best_s1 - top_deep_min;
                for (ci, deep_sc) in reranked {
                    candidates[ci].1 = (candidates[ci].1 + 2 * (deep_sc + shift)) / 3;
                }
                candidates.sort_unstable_by_key(|&(idx, r)| (r, idx));
            }
        }

        // Stage 3: PIMC Multi-World Beam Continuation on close top roots
        if cfg.pimc_worlds > 0
            && cfg.pimc_horizon > 0
            && total_known > 1
            && best_goal.is_none()
            && !is_endgame_exact
            && candidates.len() > 1
        {
            let best_s1 = candidates[0].1;
            let k_limit = cfg.pimc_roots.max(1).min(candidates.len());
            let mut active_k = 0usize;
            for (ci, &(_, s1_sc)) in candidates.iter().take(k_limit).enumerate() {
                if ci > 0 && s1_sc - best_s1 > cfg.pimc_margin {
                    break;
                }
                active_k += 1;
            }
            if active_k > 1 {
                let h = cfg.pimc_horizon.min(8);
                let w_cnt = cfg.pimc_worlds.min(16);
                let mut world_seqs = [[0u8; 8]; 16];
                let mut world_spawns = [0u64; 16];

                // Stratify first unknown piece across active bits of bag_mask to cut MC variance
                let mut bag_bits = [0u8; 7];
                let mut bag_n = 0usize;
                let mut bm = bag_mask;
                while bm != 0 {
                    bag_bits[bag_n] = bm.trailing_zeros() as u8;
                    bag_n += 1;
                    bm &= bm - 1;
                }
                let mut shuffle_rng = crn_seed ^ 0xA0761D6478BD642F;
                for i in (1..bag_n).rev() {
                    shuffle_rng = shuffle_rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let j = ((shuffle_rng >> 32) as usize) % (i + 1);
                    bag_bits.swap(i, j);
                }

                for w in 0..w_cnt {
                    let mut bag = bag_mask;
                    let mut w_rng = crn_seed
                        ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                        ^ 0xBF58476D1CE4E5B9;
                    if bag_n > 0 {
                        let p0 = bag_bits[w % bag_n];
                        world_seqs[w][0] = p0;
                        bag &= !(1u8 << p0);
                        if bag == 0 {
                            bag = 0x7F;
                        }
                        for step in 1..h {
                            world_seqs[w][step] = Self::draw_from_bag(&mut bag, &mut w_rng);
                        }
                    } else {
                        for step in 0..h {
                            world_seqs[w][step] = Self::draw_from_bag(&mut bag, &mut w_rng);
                        }
                    }
                    world_spawns[w] = w_rng ^ 0xD6E8FEB86659FD93;
                }

                let mut pimc_scores: [i64; 16] = [0; 16];
                let eval_k = active_k.min(16);
                for ci in 0..eval_k {
                    let root_idx = candidates[ci].0;
                    let target_seeds = cfg.pimc_seed_leaves.clamp(1, 12);
                    let mut seeds = [BeamNode {
                        board: root_board,
                        held: None,
                        q_cursor: 0,
                        rem_garbage: 0,
                        nds_used: 0,
                        no_g_moves: 0,
                        first_idx: root_idx,
                        score: 0,
                    }; 12];
                    let mut seed_cnt = 0usize;
                    if let Some(&leaf_i) = self.best_leaf_idx.get(&root_idx) {
                        seeds[0] = self.cur_beam[leaf_i];
                        seed_cnt = 1;
                    }
                    // First pass: ensure diverse rem_garbage leaves enter PIMC for this root
                    for &node in &self.cur_beam {
                        if seed_cnt >= target_seeds {
                            break;
                        }
                        if node.first_idx == root_idx
                            && !seeds[..seed_cnt].iter().any(|s| s.rem_garbage == node.rem_garbage)
                        {
                            seeds[seed_cnt] = node;
                            seed_cnt += 1;
                        }
                    }
                    // Second pass: fill remaining seed slots by best score
                    for &node in &self.cur_beam {
                        if seed_cnt >= target_seeds {
                            break;
                        }
                        if node.first_idx == root_idx
                            && !seeds[..seed_cnt].iter().any(|s| {
                                s.board == node.board && s.held == node.held && s.rem_garbage == node.rem_garbage
                            })
                        {
                            seeds[seed_cnt] = node;
                            seed_cnt += 1;
                        }
                    }

                    let mut sum_w: i64 = 0;
                    let mut w_scores = [0i64; 32];
                    let w_lim = w_cnt.min(32);
                    for w in 0..w_lim {
                        let (w_sc, evals) = self.pimc_eval_root(
                            &seeds[..seed_cnt],
                            &q[..q_len],
                            &world_seqs[w][..h],
                            world_spawns[w],
                            cfg,
                        );
                        nodes_evaluated += evals;
                        sum_w += w_sc;
                        w_scores[w] = w_sc;
                    }
                    let mean_sc = sum_w / (w_lim as i64);
                    let cvar_pct = cfg.root_pimc_cvar_pct.clamp(-101, 100);
                    pimc_scores[ci] = if cvar_pct > 0 && w_lim >= 4 {
                        let tail_k = (w_lim + 3) / 4;
                        w_scores[..w_lim].sort_unstable_by(|a, b| b.cmp(a));
                        let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                        let tail_sc = tail_sum / (tail_k as i64);
                        ((100 - cvar_pct) * mean_sc + cvar_pct * tail_sc) / 100
                    } else if cvar_pct <= -101 && w_lim >= 2 {
                        w_scores[..w_lim].iter().copied().min().unwrap_or(mean_sc)
                    } else if cvar_pct < 0 && w_lim >= 4 {
                        let opt_pct = -cvar_pct;
                        let tail_k = (w_lim + 3) / 4;
                        w_scores[..w_lim].sort_unstable();
                        let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                        let tail_sc = tail_sum / (tail_k as i64);
                        ((100 - opt_pct) * mean_sc + opt_pct * tail_sc) / 100
                    } else {
                        mean_sc
                    };
                }

                let min_pimc = pimc_scores[..eval_k].iter().copied().min().unwrap_or(0);
                let shift = best_s1 - min_pimc;
                let pw = cfg.pimc_weight_pct.clamp(0, 100);
                for ci in 0..eval_k {
                    candidates[ci].1 = ((100 - pw) * candidates[ci].1 + pw * (pimc_scores[ci] + shift)) / 100;
                }
                candidates[..eval_k].sort_unstable_by_key(|&(idx, r)| (r, idx));
            }
        }

        // Stage 4: Root-Level CRN-PIMC (evaluate top candidate roots directly from depth 1 across
        // W deterministic (hole-stream, bag-tail) worlds with true Cheese spawn at every step).
        let skip_root_pimc = if cfg.pimc_endgame {
            false
        } else {
            is_endgame_exact || (rem_g0 <= (total_known as u16) && rem_g0 == garbage_rows)
        };
        if cfg.root_pimc_worlds > 0
            && cfg.root_pimc_horizon > 0
            && total_known > 1
            && best_goal.is_none()
            && !skip_root_pimc
            && (candidates.len() > 1 || self.unique_root_idxs.len() > 1)
        {
            if cfg.root_pimc_prescreen_worlds > 0 && self.unique_root_idxs.len() > candidates.len() {
                let tail_base = candidates.last().map_or(0, |x| x.1) + 500;
                let min_d1 = self.unique_root_idxs.iter().map(|x| x.1).min().unwrap_or(0);
                let mut extra: Vec<(u16, i64)> = self
                    .unique_root_idxs
                    .iter()
                    .copied()
                    .filter(|&(ur_idx, _)| !candidates.iter().any(|&(idx, _)| idx == ur_idx))
                    .collect();
                extra.sort_unstable_by_key(|x| (x.1, x.0));
                for (ur_idx, d1_sc) in extra {
                    candidates.push((ur_idx, tail_base + (d1_sc - min_d1)));
                }
            }

            let best_s1 = candidates[0].1;
            let max_k = if cfg.root_pimc_prescreen_worlds > 0 { 48 } else { 14 };
            let k_limit = cfg.root_pimc_roots.clamp(1, max_k).min(candidates.len());
            let mut active_roots: Vec<(usize, i64)> = Vec::with_capacity(k_limit + 2);
            let mut has_0ds = false;
            let mut has_ds1 = false;

            for (ci, &(root_idx, s1_sc)) in candidates.iter().enumerate() {
                let fp = self.root_places[root_idx as usize];
                let mut b_tmp = root_board;
                let o_tmp = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (_, ds_tmp, _) = b_tmp.place_and_sift(o_tmp, fp.norm_i, fp.norm_j);
                let within_margin = cfg.root_pimc_prescreen_worlds > 0
                    || (cfg.pimc_endgame && is_endgame_exact)
                    || ci == 0
                    || s1_sc - best_s1 <= cfg.root_pimc_margin;
                if active_roots.len() < k_limit && within_margin {
                    active_roots.push((ci, s1_sc));
                    if ds_tmp == 0 {
                        has_0ds = true;
                    } else {
                        has_ds1 = true;
                    }
                } else if cfg.root_pimc_prescreen_worlds == 0 {
                    // Ensure at least one competitive 0ds and ds>0 alternative enters CRN-PIMC
                    if !has_0ds && ds_tmp == 0 && s1_sc - best_s1 <= cfg.root_pimc_margin * 2 {
                        active_roots.push((ci, s1_sc));
                        has_0ds = true;
                    } else if !has_ds1 && ds_tmp > 0 && s1_sc - best_s1 <= cfg.root_pimc_margin * 2 {
                        active_roots.push((ci, s1_sc));
                        has_ds1 = true;
                    }
                    if active_roots.len() >= k_limit + 2 || (has_0ds && has_ds1 && active_roots.len() >= k_limit) {
                        break;
                    }
                } else {
                    break;
                }
            }

            // Optional 1-ply pre-spawn ResNet root-proposal rescue: prevents Stage-1 BC-4 from
            // pruning high-value Polaris-style root moves before 8-ply CRN-PIMC evaluates them.
            if cfg.resnet_root_propose > 0 && cfg.resnet_sock.is_some() && !self.root_places.is_empty() {
                let sock = cfg.resnet_sock.as_deref().unwrap();
                self.resnet_pack.clear();
                for &fp in &self.root_places {
                    let mut b2 = root_board;
                    let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                    let rem2 = rem_g0.saturating_sub(ds2 as u16);
                    let (held2, q_start) = if hold0.is_some() {
                        if fp.did_hold { (cur0, 1usize) } else { (hold0, 1usize) }
                    } else if fp.did_hold {
                        (cur0, 2usize)
                    } else {
                        (None, 1usize)
                    };
                    let mut next5 = [7u8; 5];
                    for k in 0..5 {
                        if q_start + k < q_len {
                            next5[k] = q[q_start + k];
                        }
                    }
                    let (rl, rds) = if cfg.resnet_no_trans { (0u8, 0u8) } else { (l2, ds2) };
                    Self::pack_resnet_rec(&mut self.resnet_pack, &b2, rem2, held2, next5, bag_mask, rl, rds);
                }
                let r_out = self.eval_resnet_packed(sock);
                let mut order: Vec<(usize, f32)> = r_out
                    .iter()
                    .enumerate()
                    .map(|(i, &(_logit, val))| (i, val))
                    .collect();
                order.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let rescue_k = cfg.resnet_root_propose.min(order.len());
                for &(r_idx, _) in &order[..rescue_k] {
                    let r_u16 = r_idx as u16;
                    let ci = if let Some(pos) = candidates.iter().position(|&(idx, _)| idx == r_u16) {
                        pos
                    } else {
                        candidates.push((r_u16, best_s1 + cfg.root_pimc_margin * 2));
                        candidates.len() - 1
                    };
                    if !active_roots.iter().any(|&(a_ci, _)| a_ci == ci) {
                        active_roots.push((ci, candidates[ci].1));
                    }
                }
            }

            if active_roots.len() > 1 {
                let w_cnt = cfg.root_pimc_worlds.clamp(1, 24);
                let h = if cfg.root_pimc_horizon == 99 {
                    target_depth.saturating_sub(1).max(1)
                } else {
                    cfg.root_pimc_horizon.clamp(1, 16)
                };
                let ds_q_need = if cfg.root_pimc_ds_target > 0 {
                    cfg.root_pimc_ds_target * 2 + 10
                } else {
                    0
                };
                let need_q_len = (q_len + h.max(ds_q_need) + cfg.root_pimc_nc_steps + 3).min(64);
                let mut world_qs = [[0u8; 64]; 24];
                let mut world_bags = [[0x7Fu8; 64]; 24];
                let mut world_holes = [[0u16; 48]; 24];
                let mut world_end_bags = [0x7Fu8; 24];

                // Stratify first unknown piece across active bits of bag_mask
                let mut bag_bits = [0u8; 7];
                let mut bag_n = 0usize;
                let mut bm = bag_mask;
                while bm != 0 {
                    bag_bits[bag_n] = bm.trailing_zeros() as u8;
                    bag_n += 1;
                    bm &= bm - 1;
                }
                let mut shuffle_rng = crn_seed ^ 0xA0761D6478BD642F;
                for i in (1..bag_n).rev() {
                    shuffle_rng = shuffle_rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let j = ((shuffle_rng >> 32) as usize) % (i + 1);
                    bag_bits.swap(i, j);
                }

                let init_prev_hole = if root_board.garbage_rows > 0 {
                    let h0 = (!root_board.data[0] & 0x3FF).trailing_zeros() as u16;
                    if h0 < 10 { Some(h0) } else { None }
                } else {
                    None
                };

                // Stratify 1st-hole offsets without replacement over shuffled 1..=9 blocks
                let mut first_offs = [1u16; 24];
                let mut hole_shuf_rng = crn_seed ^ 0x94D049BB133111EB;
                for blk in 0..3usize {
                    let mut perm = [1u16, 2, 3, 4, 5, 6, 7, 8, 9];
                    for i in (1..9usize).rev() {
                        hole_shuf_rng = hole_shuf_rng
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let j = ((hole_shuf_rng >> 32) as usize) % (i + 1);
                        perm.swap(i, j);
                    }
                    for r in 0..9usize {
                        let idx = blk * 9 + r;
                        if idx < 24 {
                            first_offs[idx] = perm[r];
                        }
                    }
                }

                let nested_g = cfg.root_pimc_nested_groups;
                let nested_active = nested_g > 0
                    && w_cnt >= nested_g
                    && w_cnt % nested_g == 0
                    && w_cnt / nested_g >= 2;
                if nested_active {
                    // Direct G x M outer-group stratified sampling:
                    // - Outer group `g in 0..nested_g` stratifies `q[q_len]` via `bag_bits[g % bag_n]`
                    //   (avoiding `w0 = g*m_inner` aliasing when `bag_n` is 2 or 4) and `first_offs[g]`.
                    // - Inner worlds `u in 0..m_inner` share `q[q_len]` and stratify `q[q_len + 1]`
                    //   over the remaining bag; exact per-root `spawn_0(root_fp)` hole branching is
                    //   constructed inside `root_pimc_eval_all_lockstep_resnet` (zero unrevealed hole leakage).
                    let m_inner = w_cnt / nested_g;
                    for g in 0..nested_g {
                        let w0 = g * m_inner;
                        let mut g_rng = crn_seed
                            ^ ((g as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                            ^ 0xBF58476D1CE4E5B9;
                        let mut g_bag = bag_mask;
                        let p0_opt = if q_len < need_q_len {
                            let p0 = if bag_n > 0 {
                                let p = bag_bits[g % bag_n];
                                g_bag &= !(1u8 << p);
                                if g_bag == 0 {
                                    g_bag = 0x7F;
                                }
                                p
                            } else {
                                Self::draw_from_bag(&mut g_bag, &mut g_rng)
                            };
                            Some(p0)
                        } else {
                            None
                        };

                        let mut inner_bits = [0u8; 7];
                        let mut inner_n = 0usize;
                        let mut ibm = g_bag;
                        while ibm != 0 {
                            inner_bits[inner_n] = ibm.trailing_zeros() as u8;
                            inner_n += 1;
                            ibm &= ibm - 1;
                        }
                        let mut ishf_rng = g_rng ^ 0xA0761D6478BD642F;
                        for i in (1..inner_n).rev() {
                            ishf_rng = ishf_rng
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let j = ((ishf_rng >> 32) as usize) % (i + 1);
                            inner_bits.swap(i, j);
                        }

                        let mut gh_rng = g_rng ^ 0xD6E8FEB86659FD93;
                        let mut g_prev_h = match init_prev_hole {
                            Some(ph) => ph,
                            None => {
                                gh_rng = gh_rng
                                    .wrapping_mul(6364136223846793005)
                                    .wrapping_add(1442695040888963407);
                                ((gh_rng >> 32) as u16) % 10
                            }
                        };
                        for k in 0..48 {
                            let off = if k == 0 && init_prev_hole.is_some() {
                                first_offs[g]
                            } else {
                                gh_rng = gh_rng
                                    .wrapping_mul(6364136223846793005)
                                    .wrapping_add(1442695040888963407);
                                (((gh_rng >> 32) as u16) % 9) + 1
                            };
                            g_prev_h = (g_prev_h + off) % 10;
                            world_holes[w0][k] = g_prev_h;
                        }

                        for u in 0..m_inner {
                            let w = w0 + u;
                            for i in 0..q_len {
                                world_qs[w][i] = q[i];
                                world_bags[w][i] = bag_mask;
                            }
                            let mut bag = g_bag;
                            let mut w_rng = crn_seed
                                ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                                ^ 0x517CC1B727220A95;
                            if let Some(p0) = p0_opt {
                                world_qs[w][q_len] = p0;
                                world_bags[w][q_len] = bag;
                                if q_len + 1 < need_q_len {
                                    if inner_n > 0 {
                                        let p1 = inner_bits[u % inner_n];
                                        world_qs[w][q_len + 1] = p1;
                                        bag &= !(1u8 << p1);
                                        if bag == 0 {
                                            bag = 0x7F;
                                        }
                                        world_bags[w][q_len + 1] = bag;
                                        for step in (q_len + 2)..need_q_len {
                                            world_qs[w][step] =
                                                Self::draw_from_bag(&mut bag, &mut w_rng);
                                            world_bags[w][step] = bag;
                                        }
                                    } else {
                                        for step in (q_len + 1)..need_q_len {
                                            world_qs[w][step] =
                                                Self::draw_from_bag(&mut bag, &mut w_rng);
                                            world_bags[w][step] = bag;
                                        }
                                    }
                                }
                            }
                            world_end_bags[w] = bag;
                            if u > 0 {
                                let mut ih_rng = w_rng ^ 0xD6E8FEB86659FD93;
                                let mut prev_h = match init_prev_hole {
                                    Some(ph) => ph,
                                    None => {
                                        ih_rng = ih_rng
                                            .wrapping_mul(6364136223846793005)
                                            .wrapping_add(1442695040888963407);
                                        ((ih_rng >> 32) as u16) % 10
                                    }
                                };
                                for k in 0..48 {
                                    ih_rng = ih_rng
                                        .wrapping_mul(6364136223846793005)
                                        .wrapping_add(1442695040888963407);
                                    let off = (((ih_rng >> 32) as u16) % 9) + 1;
                                    prev_h = (prev_h + off) % 10;
                                    world_holes[w][k] = prev_h;
                                }
                            }
                        }
                    }
                } else {
                    for w in 0..w_cnt {
                        for i in 0..q_len {
                            world_qs[w][i] = q[i];
                            world_bags[w][i] = bag_mask;
                        }
                        let mut bag = bag_mask;
                        let mut w_rng = crn_seed
                            ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                            ^ 0xBF58476D1CE4E5B9;
                        if q_len < need_q_len {
                            if bag_n > 0 {
                                let p0 = bag_bits[w % bag_n];
                                world_qs[w][q_len] = p0;
                                bag &= !(1u8 << p0);
                                if bag == 0 {
                                    bag = 0x7F;
                                }
                                world_bags[w][q_len] = bag;
                                for step in (q_len + 1)..need_q_len {
                                    world_qs[w][step] = Self::draw_from_bag(&mut bag, &mut w_rng);
                                    world_bags[w][step] = bag;
                                }
                            } else {
                                for step in q_len..need_q_len {
                                    world_qs[w][step] = Self::draw_from_bag(&mut bag, &mut w_rng);
                                    world_bags[w][step] = bag;
                                }
                            }
                        }
                        world_end_bags[w] = bag;

                        let mut h_rng = w_rng ^ 0xD6E8FEB86659FD93;
                        let mut prev_h = match init_prev_hole {
                            Some(ph) => ph,
                            None => {
                                h_rng = h_rng
                                    .wrapping_mul(6364136223846793005)
                                    .wrapping_add(1442695040888963407);
                                ((h_rng >> 32) as u16) % 10
                            }
                        };
                        for k in 0..48 {
                            let off = if k == 0 && init_prev_hole.is_some() {
                                first_offs[w]
                            } else {
                                h_rng = h_rng
                                    .wrapping_mul(6364136223846793005)
                                    .wrapping_add(1442695040888963407);
                                (((h_rng >> 32) as u16) % 9) + 1
                            };
                            prev_h = (prev_h + off) % 10;
                            world_holes[w][k] = prev_h;
                        }
                    }
                }

                let unspawned_0 = (rem_g0 as usize).saturating_sub(root_board.garbage_rows as usize);

                // Phase 4A: Coarse prescreen over all active_roots -> prune to fine_k before deep eval
                let fine_k = cfg.root_pimc_fine_roots.clamp(2, 16);
                let mut fine_roots = active_roots;
                if cfg.root_pimc_prescreen_worlds > 0 && fine_roots.len() > fine_k {
                    let w_pre = cfg.root_pimc_prescreen_worlds.min(w_cnt);
                    let h_pre = h.min(6);
                    let width_pre = (cfg.root_pimc_width / 2).clamp(6, 12);
                    let mut pre_ranked: Vec<(usize, i64, i64)> = Vec::with_capacity(fine_roots.len());
                    for &(ci, s1_sc) in &fine_roots {
                        let root_idx = candidates[ci].0;
                        let fp = self.root_places[root_idx as usize];
                        let mut sum_w: i64 = 0;
                        for w in 0..w_pre {
                            let w_seed = crn_seed ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15);
                            let (w_sc, evals) = self.root_pimc_eval_world(
                                &root_board,
                                hold0,
                                cur0,
                                q_len,
                                rem_g0,
                                unspawned_0,
                                fp,
                                None,
                                &world_qs[w][..need_q_len],
                                &world_bags[w][..need_q_len],
                                world_end_bags[w],
                                &world_holes[w],
                                h_pre,
                                width_pre,
                                false,
                                w_seed,
                                cfg,
                            );
                            nodes_evaluated += evals;
                            sum_w += w_sc;
                        }
                        pre_ranked.push((ci, s1_sc, sum_w / (w_pre as i64)));
                    }
                    pre_ranked.sort_unstable_by_key(|x| (x.2, x.1, x.0));
                    let mut next_fine: Vec<(usize, i64)> = Vec::with_capacity(fine_k + 2);
                    let mut f_has_0ds = false;
                    let mut f_has_ds1 = false;
                    for &(ci, s1_sc, _) in pre_ranked.iter().take(fine_k) {
                        let fp = self.root_places[candidates[ci].0 as usize];
                        let mut b_tmp = root_board;
                        let o_tmp = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (_, ds_tmp, _) = b_tmp.place_and_sift(o_tmp, fp.norm_i, fp.norm_j);
                        if ds_tmp == 0 { f_has_0ds = true; } else { f_has_ds1 = true; }
                        next_fine.push((ci, s1_sc));
                    }
                    if !f_has_0ds || !f_has_ds1 {
                        for &(ci, s1_sc, _) in pre_ranked.iter().skip(fine_k) {
                            let fp = self.root_places[candidates[ci].0 as usize];
                            let mut b_tmp = root_board;
                            let o_tmp = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                            let (_, ds_tmp, _) = b_tmp.place_and_sift(o_tmp, fp.norm_i, fp.norm_j);
                            if !f_has_0ds && ds_tmp == 0 {
                                next_fine.push((ci, s1_sc));
                                f_has_0ds = true;
                            } else if !f_has_ds1 && ds_tmp > 0 {
                                next_fine.push((ci, s1_sc));
                                f_has_ds1 = true;
                            }
                            if f_has_0ds && f_has_ds1 { break; }
                        }
                    }
                    fine_roots = next_fine;
                }

                let eval_k = fine_roots.len();
                let mut pimc_scores = vec![0i64; eval_k];
                let width_fine = cfg.root_pimc_width.max(4);
                let cvar_pct = cfg.root_pimc_cvar_pct.clamp(-101, 100);
                let use_lockstep_resnet = cfg.resnet_blend_pct > 0
                    && cfg.resnet_sock.is_some()
                    && cfg.root_pimc_mlp_rerank_k > 0
                    && cfg.spatial_model.is_some()
                    && cfg.root_pimc_ds_target == 0
                    && cfg.root_pimc_nc_steps == 0
                    && cfg.rollout_top_k == 0
                    && !cfg.spatial_rerank_only;

                if use_lockstep_resnet {
                    let fps: Vec<FastPlace> = fine_roots
                        .iter()
                        .map(|&(ci, _)| self.root_places[candidates[ci].0 as usize])
                        .collect();
                    let (all_w_scores, evals) = self.root_pimc_eval_all_lockstep_resnet(
                        &root_board,
                        hold0,
                        cur0,
                        q_len,
                        rem_g0,
                        unspawned_0,
                        &fps,
                        w_cnt,
                        need_q_len,
                        &world_qs,
                        &world_bags,
                        &world_end_bags,
                        &world_holes,
                        crn_seed,
                        h,
                        width_fine,
                        cfg,
                    );
                    nodes_evaluated += evals;
                    for ai in 0..eval_k {
                        let mut sum_w: i64 = 0;
                        let mut w_scores = [0i64; 24];
                        for w in 0..w_cnt {
                            let w_sc = all_w_scores[ai * w_cnt + w];
                            sum_w += w_sc;
                            w_scores[w] = w_sc;
                        }
                        let mean_sc = sum_w / (w_cnt as i64);
                        pimc_scores[ai] = if cvar_pct > 0 && w_cnt >= 4 {
                            let tail_k = (w_cnt + 3) / 4;
                            w_scores[..w_cnt].sort_unstable_by(|a, b| b.cmp(a));
                            let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                            let tail_sc = tail_sum / (tail_k as i64);
                            ((100 - cvar_pct) * mean_sc + cvar_pct * tail_sc) / 100
                        } else if cvar_pct <= -101 && w_cnt >= 2 {
                            w_scores[..w_cnt].iter().copied().min().unwrap_or(mean_sc)
                        } else if cvar_pct < 0 && w_cnt >= 4 {
                            let opt_pct = -cvar_pct;
                            let tail_k = (w_cnt + 3) / 4;
                            w_scores[..w_cnt].sort_unstable();
                            let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                            let tail_sc = tail_sum / (tail_k as i64);
                            ((100 - opt_pct) * mean_sc + opt_pct * tail_sc) / 100
                        } else {
                            mean_sc
                        };
                    }
                } else {
                    for (ai, &(ci, _)) in fine_roots.iter().enumerate() {
                        let root_idx = candidates[ci].0;
                        let fp = self.root_places[root_idx as usize];
                        let mut sum_w: i64 = 0;
                        let mut w_scores = [0i64; 24];
                        for w in 0..w_cnt {
                            let w_seed = crn_seed ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15);
                            let (w_sc, evals) = self.root_pimc_eval_world(
                                &root_board,
                                hold0,
                                cur0,
                                q_len,
                                rem_g0,
                                unspawned_0,
                                fp,
                                None,
                                &world_qs[w][..need_q_len],
                                &world_bags[w][..need_q_len],
                                world_end_bags[w],
                                &world_holes[w],
                                h,
                                width_fine,
                                true,
                                w_seed,
                                cfg,
                            );
                            nodes_evaluated += evals;
                            sum_w += w_sc;
                            w_scores[w] = w_sc;
                        }
                        let mean_sc = sum_w / (w_cnt as i64);
                        pimc_scores[ai] = if cvar_pct > 0 && w_cnt >= 4 {
                            let tail_k = (w_cnt + 3) / 4;
                            w_scores[..w_cnt].sort_unstable_by(|a, b| b.cmp(a));
                            let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                            let tail_sc = tail_sum / (tail_k as i64);
                            ((100 - cvar_pct) * mean_sc + cvar_pct * tail_sc) / 100
                        } else if cvar_pct <= -101 && w_cnt >= 2 {
                            w_scores[..w_cnt].iter().copied().min().unwrap_or(mean_sc)
                        } else if cvar_pct < 0 && w_cnt >= 4 {
                            let opt_pct = -cvar_pct;
                            let tail_k = (w_cnt + 3) / 4;
                            w_scores[..w_cnt].sort_unstable();
                            let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                            let tail_sc = tail_sum / (tail_k as i64);
                            ((100 - opt_pct) * mean_sc + opt_pct * tail_sc) / 100
                        } else {
                            mean_sc
                        };
                    }
                }

                // Opt-in 1-ply pre-spawn BC-4 prior (0 = completely disabled, bit-identical default)
                if cfg.root_step1_prior_pct > 0 && eval_k >= 2 {
                    let mut s1_pre = [0i64; 32];
                    let mut min_s1 = i64::MAX;
                    let lim_k = eval_k.min(32);
                    for ai in 0..lim_k {
                        let fp = self.root_places[candidates[fine_roots[ai].0].0 as usize];
                        let mut b_pre = root_board;
                        let o0 = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (_l0, ds0, _) = b_pre.place_and_sift(o0, fp.norm_i, fp.norm_j);
                        let rem1 = rem_g0.saturating_sub(ds0 as u16);
                        let (held1, qc1) = if hold0.is_some() {
                            if fp.did_hold {
                                (cur0, if cur0.is_some() { 1 } else { 0 })
                            } else {
                                (hold0, 1.min(q_len))
                            }
                        } else if fp.did_hold {
                            (cur0, 2.min(q_len))
                        } else {
                            (None, 1.min(q_len))
                        };
                        let ih1 = Self::hand_piece(held1, qc1, &q[..q_len]);
                        let av1 = Self::avail_mask_from_q(held1, qc1, &q[..q_len], bag_mask);
                        let sc1 = if rem1 == 0 && b_pre.rows < 20 {
                            -15_000_000
                        } else {
                            Self::eval_state(&b_pre, rem1, ih1, av1, cfg)
                        };
                        s1_pre[ai] = sc1;
                        if sc1 > -10_000_000 && sc1 < min_s1 {
                            min_s1 = sc1;
                        }
                    }
                    if min_s1 < i64::MAX {
                        for ai in 0..lim_k {
                            if pimc_scores[ai] > -10_000_000
                                && pimc_scores[ai] < 4_000_000
                                && s1_pre[ai] > -10_000_000
                            {
                                pimc_scores[ai] +=
                                    (cfg.root_step1_prior_pct * (s1_pre[ai] - min_s1)) / 100;
                            }
                        }
                    }
                }

                // Phase 4B: Top-K 2-Ply Non-Clairvoyant Expectimax Rerank
                // Eliminates step-2 Strategy Fusion by enforcing a shared a_2 across all W worlds:
                //   Q_nc2(a_1) = min_{a_2} E_w[ V(a_1, a_2, w) ]
                if cfg.root_pimc_d2_top_k > 0 && eval_k >= 2 && h >= 2 && root_board.garbage_rows > 0 {
                    let mut order: Vec<usize> = (0..eval_k).collect();
                    order.sort_unstable_by_key(|&ai| (pimc_scores[ai], ai));
                    let best_p1 = pimc_scores[order[0]];
                    if best_p1 > -10_000_000 && pimc_scores[order[1]] - best_p1 <= 120 {
                        let d2_k = cfg.root_pimc_d2_top_k.min(eval_k);
                        let mut d2_active: Vec<usize> = Vec::with_capacity(d2_k);
                        for &ai in order.iter().take(d2_k) {
                            if ai == order[0] || pimc_scores[ai] - best_p1 <= 150 {
                                d2_active.push(ai);
                            }
                        }
                        let mut all_valid = d2_active.len() >= 2;
                        let mut d2_prepped: Vec<(usize, FastPlace, Vec<FastPlace>)> =
                            Vec::with_capacity(d2_active.len());
                        if all_valid {
                            for &ai in &d2_active {
                                let fp = self.root_places[candidates[fine_roots[ai].0].0 as usize];
                                let mut b0 = root_board;
                                let o0 = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                                let (lines0, ds0, _) = b0.place_and_sift(o0, fp.norm_i, fp.norm_j);
                                let rem0 = rem_g0.saturating_sub(ds0 as u16);
                                if rem0 == 0 || b0.garbage_rows == 0 {
                                    all_valid = false;
                                    break;
                                }
                                let g_before_spawn = b0.garbage_rows as usize;
                                if !Self::spawn_cheese_from_stream(
                                    &mut b0,
                                    rem0,
                                    lines0,
                                    cfg.root_pimc_steady_g4,
                                    unspawned_0,
                                    &world_holes[0],
                                ) {
                                    all_valid = false;
                                    break;
                                }
                                let num_new = (b0.garbage_rows as usize).saturating_sub(g_before_spawn);
                                let (held0, qc0) = if hold0.is_some() {
                                    if fp.did_hold {
                                        (cur0, if cur0.is_some() { 1 } else { 0 })
                                    } else {
                                        (hold0, 1.min(q_len))
                                    }
                                } else if fp.did_hold {
                                    (cur0, 2.min(q_len))
                                } else {
                                    (None, 1.min(q_len))
                                };
                                let (c_nh2, c_h2) = if held0.is_some() {
                                    (if qc0 < need_q_len { Some(world_qs[0][qc0]) } else { None }, held0)
                                } else {
                                    (
                                        if qc0 < need_q_len { Some(world_qs[0][qc0]) } else { None },
                                        if qc0 + 1 < need_q_len { Some(world_qs[0][qc0 + 1]) } else { None },
                                    )
                                };
                                self.pgen.generate_for_state(&self.fst, &b0, c_nh2, c_h2, &mut self.tmp_places);
                                if self.tmp_places.is_empty() {
                                    all_valid = false;
                                    break;
                                }
                                // Score all legal step-2 moves with 1-ply eval to pick top 6 (preserving 0ds & ds1)
                                // Skip placements touching or resting on newly spawned rows (0..num_new),
                                // whose hole column varies across sampled worlds.
                                let mut d2_scored: Vec<(FastPlace, i64, u8)> = Vec::with_capacity(self.tmp_places.len());
                                for &fp2 in &self.tmp_places {
                                    if num_new > 0 && (fp2.norm_i as usize) <= num_new {
                                        continue;
                                    }
                                    let mut b2 = b0;
                                    let o2 = &self.fst.shapes[fp2.color_idx as usize].orients[fp2.tf.2 as usize];
                                    let (l2, ds2, _) = b2.place_and_sift(o2, fp2.norm_i, fp2.norm_j);
                                    let r2 = rem0.saturating_sub(ds2 as u16);
                                    if r2 == 0 && b2.rows < 20 {
                                        d2_scored.push((fp2, -15_000_000 + 200 + (b2.rows as i64) * 5, ds2));
                                        continue;
                                    }
                                    if !Self::spawn_cheese_from_stream(
                                        &mut b2,
                                        r2,
                                        l2,
                                        cfg.root_pimc_steady_g4,
                                        unspawned_0,
                                        &world_holes[0],
                                    ) {
                                        continue;
                                    }
                                    let (nh2, nqc2) = if held0.is_some() {
                                        if fp2.did_hold {
                                            (c_nh2, if c_nh2.is_some() { qc0 + 1 } else { qc0 })
                                        } else {
                                            (held0, qc0 + 1)
                                        }
                                    } else if fp2.did_hold {
                                        (c_nh2, qc0 + 2)
                                    } else {
                                        (None, qc0 + 1)
                                    };
                                    let nqc2 = nqc2.min(need_q_len);
                                    let ih2 = Self::hand_piece(nh2, nqc2, &world_qs[0][..need_q_len]);
                                    let av2 = Self::avail_mask_from_q(nh2, nqc2, &world_qs[0][..need_q_len], world_end_bags[0]);
                                    let sc2 = Self::eval_state(&b2, r2, ih2, av2, cfg);
                                    nodes_evaluated += 1;
                                    d2_scored.push((fp2, sc2, ds2));
                                }
                                if d2_scored.is_empty() {
                                    all_valid = false;
                                    break;
                                }
                                d2_scored.sort_unstable_by_key(|x| x.1);
                                let d2_m = 6usize;
                                let mut picked: Vec<FastPlace> = Vec::with_capacity(d2_m + 1);
                                let mut p_has_0 = false;
                                let mut p_has_1 = false;
                                for &(fp2, _, ds2) in d2_scored.iter().take(d2_m) {
                                    if ds2 == 0 { p_has_0 = true; } else { p_has_1 = true; }
                                    picked.push(fp2);
                                }
                                if !p_has_0 || !p_has_1 {
                                    for &(fp2, _, ds2) in d2_scored.iter().skip(d2_m) {
                                        if !p_has_0 && ds2 == 0 {
                                            picked.push(fp2);
                                            p_has_0 = true;
                                        } else if !p_has_1 && ds2 > 0 {
                                            picked.push(fp2);
                                            p_has_1 = true;
                                        }
                                        if p_has_0 && p_has_1 {
                                            break;
                                        }
                                    }
                                }
                                d2_prepped.push((ai, fp, picked));
                            }
                        }

                        if all_valid {
                            let width_d2 = (width_fine * 3 / 4).clamp(12, 24);
                            let mut d2_mask = vec![false; eval_k];
                            let mut d2_max = i64::MIN;
                            for (ai, fp, picked_a2) in d2_prepped {
                                d2_mask[ai] = true;
                                let mut best_a2_sc = i64::MAX;
                                for fp2 in picked_a2 {
                                    let mut sum_w: i64 = 0;
                                    let mut w_scores = [0i64; 24];
                                    for w in 0..w_cnt {
                                        let w_seed = crn_seed ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15);
                                        let (w_sc, evals) = self.root_pimc_eval_world(
                                            &root_board,
                                            hold0,
                                            cur0,
                                            q_len,
                                            rem_g0,
                                            unspawned_0,
                                            fp,
                                            Some(fp2),
                                            &world_qs[w][..need_q_len],
                                            &world_bags[w][..need_q_len],
                                            world_end_bags[w],
                                            &world_holes[w],
                                            h,
                                            width_d2,
                                            true,
                                            w_seed,
                                            cfg,
                                        );
                                        nodes_evaluated += evals;
                                        sum_w += w_sc;
                                        w_scores[w] = w_sc;
                                    }
                                    let mean_sc = sum_w / (w_cnt as i64);
                                    let agg_sc = if cvar_pct > 0 && w_cnt >= 4 {
                                        let tail_k = (w_cnt + 3) / 4;
                                        w_scores[..w_cnt].sort_unstable_by(|a, b| b.cmp(a));
                                        let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                                        let tail_sc = tail_sum / (tail_k as i64);
                                        ((100 - cvar_pct) * mean_sc + cvar_pct * tail_sc) / 100
                                    } else if cvar_pct <= -101 && w_cnt >= 2 {
                                        w_scores[..w_cnt].iter().copied().min().unwrap_or(mean_sc)
                                    } else if cvar_pct < 0 && w_cnt >= 4 {
                                        let opt_pct = -cvar_pct;
                                        let tail_k = (w_cnt + 3) / 4;
                                        w_scores[..w_cnt].sort_unstable();
                                        let tail_sum: i64 = w_scores[..tail_k].iter().sum();
                                        let tail_sc = tail_sum / (tail_k as i64);
                                        ((100 - opt_pct) * mean_sc + opt_pct * tail_sc) / 100
                                    } else {
                                        mean_sc
                                    };
                                    if agg_sc < best_a2_sc {
                                        best_a2_sc = agg_sc;
                                    }
                                }
                                pimc_scores[ai] = best_a2_sc;
                                if best_a2_sc > d2_max {
                                    d2_max = best_a2_sc;
                                }
                            }
                            for ai in 0..eval_k {
                                if !d2_mask[ai] && pimc_scores[ai] <= d2_max {
                                    pimc_scores[ai] = d2_max + 200;
                                }
                            }
                        }
                    }
                }

                self.last_pimc_reranked.clear();
                for (ai, &(ci, _)) in fine_roots.iter().enumerate() {
                    let root_idx = candidates[ci].0;
                    self.last_pimc_reranked
                        .push((self.root_places[root_idx as usize], pimc_scores[ai]));
                }
                self.last_pimc_reranked.sort_unstable_by_key(|&(_, sc)| sc);

                let min_pimc = pimc_scores.iter().copied().min().unwrap_or(0);
                let shift = best_s1 - min_pimc;
                let pw = cfg.root_pimc_weight_pct.clamp(0, 100);
                // Put reranked roots into a fresh sorted order and place unselected roots after them
                let mut selected_mask = vec![false; candidates.len()];
                let mut reranked_list: Vec<(u16, i64)> = Vec::with_capacity(eval_k);
                for (ai, &(ci, s1_sc)) in fine_roots.iter().enumerate() {
                    selected_mask[ci] = true;
                    let comb = ((100 - pw) * s1_sc + pw * (pimc_scores[ai] + shift)) / 100;
                    reranked_list.push((candidates[ci].0, comb));
                }
                reranked_list.sort_unstable_by_key(|&(idx, r)| (r, idx));
                let mut rest_list: Vec<(u16, i64)> = Vec::with_capacity(candidates.len() - eval_k);
                for (ci, &pair) in candidates.iter().enumerate() {
                    if !selected_mask[ci] {
                        rest_list.push(pair);
                    }
                }
                candidates.clear();
                candidates.extend_from_slice(&reranked_list);
                candidates.extend_from_slice(&rest_list);
            }
        }

        self.last_top.clear();
        self.last_top_leaves.clear();
        for &(root_idx, rating) in candidates.iter().take(10) {
            let fp = self.root_places[root_idx as usize];
            let c = idx_to_color(fp.color_idx as usize).as_char();
            self.last_top
                .push((c, fp.norm_i, fp.norm_j, fp.tf.2 as u8, fp.did_hold, rating));
            if let Some(leaf) = self.cur_beam.iter().find(|n| n.first_idx == root_idx) {
                self.last_top_leaves.push((
                    root_idx,
                    leaf.rem_garbage,
                    leaf.score,
                    leaf.board.rows,
                    leaf.board.garbage_rows,
                ));
            }
        }

        for (root_idx, rating) in candidates {
            let fp = self.root_places[root_idx as usize];
            if let Some(inputs) = self.build_inputs(shtb, &snapshot.matrix, fp) {
                return Some(BeamResult {
                    best_place: fp,
                    inputs,
                    rating,
                    nodes_evaluated,
                });
            }
        }

        None
    }

    #[inline]
    fn eval_core_ex(
        board: &FastBoard,
        rem_g: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        cfg: &BeamConfig,
        allow_spatial: bool,
    ) -> i64 {
        if allow_spatial {
            if let Some(ref sm) = cfg.spatial_model {
                if let Some(ref sm2) = cfg.spatial_model_2 {
                    return sm.evaluate_board_with_bag_ensemble2(
                        sm2, board, rem_g, in_hand, avail_mask, true,
                    );
                }
                return sm.evaluate_board_with_bag(board, rem_g, in_hand, avail_mask);
            }
        }
        if let Some(ref model) = cfg.value_model {
            let m_sc = model.evaluate_board_with_bag(board, rem_g, in_hand, avail_mask);
            if cfg.value_fast_micro != 0 && m_sc > -9_000_000 && m_sc < 4_000_000 {
                let f_sc = eval_fast_with_bag(board, rem_g, in_hand, avail_mask, &cfg.weights);
                (f_sc * cfg.value_fast_micro) / 10_000 + m_sc
            } else {
                m_sc
            }
        } else if let Some(ref sm) = cfg.spatial_model {
            if let Some(ref sm2) = cfg.spatial_model_2 {
                if allow_spatial {
                    sm.evaluate_board_with_bag_ensemble2(sm2, board, rem_g, in_hand, avail_mask, true)
                } else if cfg.spatial_fast_ew_internal {
                    eval_fast_with_bag(board, rem_g, in_hand, avail_mask, &cfg.weights)
                } else {
                    sm.evaluate_board_with_bag_ensemble2(sm2, board, rem_g, in_hand, avail_mask, false)
                }
            } else if allow_spatial {
                sm.evaluate_board_with_bag(board, rem_g, in_hand, avail_mask)
            } else if cfg.spatial_fast_ew_internal {
                eval_fast_with_bag(board, rem_g, in_hand, avail_mask, &cfg.weights)
            } else if cfg.spatial_no_pe_internal {
                sm.evaluate_linear_board_with_bag_no_pe(board, rem_g, in_hand, avail_mask)
            } else {
                sm.evaluate_linear_board_with_bag(board, rem_g, in_hand, avail_mask)
            }
        } else {
            eval_fast_with_bag(board, rem_g, in_hand, avail_mask, &cfg.weights)
        }
    }

    #[inline]
    fn eval_state_ex(
        board: &FastBoard,
        rem_g: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        cfg: &BeamConfig,
        allow_spatial: bool,
    ) -> i64 {
        if (cfg.fog_spawn || cfg.root_pimc_opaque_after_d > 0) && board.has_opaque_top_garbage() {
            let g = board.garbage_rows as usize;
            let mut sum: i64 = 0;
            let mut b_tmp = *board;
            for c in 0..10u16 {
                b_tmp.data[g - 1] = EMPTY_ROW | (0x3FF & !(1u16 << c));
                sum += Self::eval_core_ex(&b_tmp, rem_g, in_hand, avail_mask, cfg, allow_spatial);
            }
            return sum / 10;
        }
        Self::eval_core_ex(board, rem_g, in_hand, avail_mask, cfg, allow_spatial)
    }

    #[inline]
    fn eval_state(
        board: &FastBoard,
        rem_g: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        cfg: &BeamConfig,
    ) -> i64 {
        Self::eval_state_ex(board, rem_g, in_hand, avail_mask, cfg, !cfg.spatial_rerank_only)
    }

    #[inline]
    fn eval_leaf_state(
        board: &FastBoard,
        rem_g: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        cfg: &BeamConfig,
    ) -> i64 {
        Self::eval_state_ex(board, rem_g, in_hand, avail_mask, cfg, true)
    }

    #[inline]
    fn eval_state_s1(
        board: &FastBoard,
        rem_g: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        cfg: &BeamConfig,
    ) -> i64 {
        if let Some(ref s1w) = cfg.stage1_weights {
            if cfg.spatial_rerank_only || cfg.spatial_model.is_none() {
                if (cfg.fog_spawn || cfg.root_pimc_opaque_after_d > 0)
                    && board.has_opaque_top_garbage()
                {
                    let g = board.garbage_rows as usize;
                    let mut sum: i64 = 0;
                    let mut b_tmp = *board;
                    for c in 0..10u16 {
                        b_tmp.data[g - 1] = EMPTY_ROW | (0x3FF & !(1u16 << c));
                        sum += eval_fast_with_bag(&b_tmp, rem_g, in_hand, avail_mask, s1w);
                    }
                    return sum / 10;
                }
                return eval_fast_with_bag(board, rem_g, in_hand, avail_mask, s1w);
            }
        }
        Self::eval_state(board, rem_g, in_hand, avail_mask, cfg)
    }


    fn endgame_eval_weights() -> EvalWeights {
        let mut w = EvalWeights::default();
        w.garbage_row = 240;
        w.piece_estimate = 20;
        w.pe_net_mode = true;
        w.stack_cell = 10;
        w.upper_cell = 6;
        w.stack_h_sq = 0;
        w.stack_over2_sq = 4;
        w.max_stack_h_excess = 14;
        w.covered_hole = 90;
        w.hole_row = 24;
        w.blocks_over_hole = 24;
        w.h1_block = 42;
        w.h1_contig_cover = 120;
        w.h1_empty_blocking = 10;
        w.h1_height = 12;
        w.h2_block = 26;
        w.h2_contig_cover = 70;
        w.h2_extra_empty = 6;
        w.h3_block = 14;
        w.h3_extra_empty = 3;
        w.h4_block = 6;
        w.h1_narrow_1 = 16;
        w.h1_narrow_2plus = 24;
        w.h1_fit_scarcity = 6;
        w.h1_unfit_hand = 20;
        w.zero_o_spot_pen = 6;
        w.bag_no_i_chute_pen = 14;
        w.open_h1_bonus = 24;
        w.combo2_bonus = 22;
        w.bumpiness = 4;
        w.sharp_diff = 5;
        w.i_dep = 35;
        w.two_well = 10;
        w.i_dep_multi = 50;
        w.i_dep_chute = 12;
        w.near_full_9_bonus = 18;
        w.near_full_8_bonus = 5;
        w.endgame_cell_taper = 18;
        w.endgame_cell_taper_rem = 5;
        w
    }

    #[inline]
    fn eval_endgame_state(
        board: &FastBoard,
        rem_g: u16,
        in_hand: Option<u8>,
        avail_mask: u8,
        end_w: &EvalWeights,
        cfg: &BeamConfig,
    ) -> i64 {
        if let Some(ref sm) = cfg.spatial_model {
            if let Some(ref sm2) = cfg.spatial_model_2 {
                let use_mlp = !cfg.spatial_rerank_only && (sm.has_mlp || sm2.has_mlp);
                sm.evaluate_board_with_bag_ensemble2(sm2, board, rem_g, in_hand, avail_mask, use_mlp)
            } else if !cfg.spatial_rerank_only && sm.has_mlp {
                sm.evaluate_board_with_bag(board, rem_g, in_hand, avail_mask)
            } else if cfg.spatial_no_pe_internal || !sm.needs_pe {
                sm.evaluate_linear_board_with_bag_no_pe(board, rem_g, in_hand, avail_mask)
            } else {
                sm.evaluate_linear_board_with_bag(board, rem_g, in_hand, avail_mask)
            }
        } else {
            eval_fast_with_bag(board, rem_g, in_hand, avail_mask, end_w)
        }
    }

    fn endgame_world_ds(
        &mut self,
        root_board: &FastBoard,
        hold0: Option<u8>,
        cur0: Option<u8>,
        q_len: usize,
        rem_g0: u16,
        root_fp: FastPlace,
        world_q: &[u8],
        end_bag: u8,
        end_w: &EvalWeights,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        let target_ds = (rem_g0 as usize).min(9);
        let mut b0 = *root_board;
        let orient0 = &self.fst.shapes[root_fp.color_idx as usize].orients[root_fp.tf.2 as usize];
        let (_, ds0, _) = b0.place_and_sift(orient0, root_fp.norm_i, root_fp.norm_j);
        let rem0 = rem_g0.saturating_sub(ds0 as u16);
        if rem0 == 0 && b0.rows < 20 {
            let res_cells: i64 = (0..b0.rows as usize)
                .map(|r| (b0.data[r] & 0x3FF).count_ones() as i64)
                .sum();
            return (1000 + res_cells * 2, 1);
        }
        if b0.rows >= 20 {
            return (1_000_000, 1);
        }

        let (held0, qc0) = if hold0.is_some() {
            if root_fp.did_hold {
                (cur0, if cur0.is_some() { 1.min(q_len) } else { 0 })
            } else {
                (hold0, 1.min(q_len))
            }
        } else if root_fp.did_hold {
            (cur0, 2.min(q_len))
        } else {
            (None, 1.min(q_len))
        };

        let in_hand0 = Self::hand_piece(held0, qc0, world_q);
        let avail0 = Self::avail_mask_from_q(held0, qc0, world_q, end_bag);
        let sc0 = 100 + Self::eval_endgame_state(&b0, rem0, in_hand0, avail0, end_w, cfg);

        let ds0_u = (ds0 as usize).min(target_ds);
        let mut buckets: [Vec<BeamNode>; 10] = Default::default();
        buckets[ds0_u].push(BeamNode {
            board: b0,
            held: held0,
            q_cursor: qc0 as u8,
            rem_garbage: rem0,
            nds_used: 0,
            no_g_moves: 1, // stores pieces_used
            first_idx: 0,
            score: sc0,
        });

        let mut evals = 1usize;
        let mut best_win: Option<(u16, i64)> = None; // (pieces_used, res_cells)
        let mut best_rem_g = rem0;
        let mut best_fb_score = sc0;
        let wq_len = world_q.len();
        let beam_w = 36usize;
        let sub_w = 20usize;
        let z_limit = 3usize;

        for ds_cur in ds0_u..target_ds {
            let mut bucket = std::mem::take(&mut buckets[ds_cur]);
            if bucket.is_empty() {
                continue;
            }
            bucket.sort_unstable_by_key(|n| (n.score, n.no_g_moves));
            if bucket[0].rem_garbage < best_rem_g
                || (bucket[0].rem_garbage == best_rem_g && bucket[0].score < best_fb_score)
            {
                best_rem_g = bucket[0].rem_garbage;
                best_fb_score = bucket[0].score;
            }

            self.pimc_beam.clear();
            self.pimc_seen.clear();
            for ch in bucket {
                if self.pimc_beam.len() >= beam_w {
                    break;
                }
                if let Some((wp, _)) = best_win {
                    if ch.no_g_moves as u16 >= wp {
                        continue;
                    }
                }
                let key = DedupKey {
                    board: ch.board,
                    held: ch.held,
                    rem_garbage: ch.q_cursor as u16,
                };
                if self.pimc_seen.insert(key) {
                    self.pimc_beam.push(ch);
                }
            }

            let mut best_next_ds_sc = i64::MAX;
            for z_sub in 0..=z_limit {
                if self.pimc_beam.is_empty() {
                    break;
                }
                if z_sub > 0
                    && best_next_ds_sc != i64::MAX
                    && self.pimc_beam[0].score > best_next_ds_sc + 600
                {
                    break;
                }
                self.pimc_next.clear();

                for i in 0..self.pimc_beam.len() {
                    let node = self.pimc_beam[i];
                    if node.rem_garbage == 0 {
                        continue;
                    }
                    let np = (node.no_g_moves as u16) + 1;
                    if let Some((wp, _)) = best_win {
                        if np > wp {
                            continue;
                        }
                    }
                    let qc = node.q_cursor as usize;
                    let (c_nh, c_h) = if node.held.is_some() {
                        let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                        (c1, node.held)
                    } else {
                        let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                        let c2 = if qc + 1 < wq_len {
                            Some(world_q[qc + 1])
                        } else {
                            None
                        };
                        (c1, c2)
                    };
                    if c_nh.is_none() && c_h.is_none() {
                        continue;
                    }

                    self.pgen
                        .generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.roll_places);

                    for &fp in &self.roll_places {
                        let mut b2 = node.board;
                        let orient =
                            &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (_, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                        let rem2 = node.rem_garbage.saturating_sub(ds as u16);

                        if rem2 == 0 && b2.rows < 20 {
                            let res_cells: i64 = (0..b2.rows as usize)
                                .map(|r| (b2.data[r] & 0x3FF).count_ones() as i64)
                                .sum();
                            let better = match best_win {
                                None => true,
                                Some((wp, wc)) => (np, res_cells) < (wp, wc),
                            };
                            if better {
                                best_win = Some((np, res_cells));
                            }
                            continue;
                        }
                        if b2.rows >= 20 {
                            continue;
                        }
                        if let Some((wp, _)) = best_win {
                            if np >= wp {
                                continue;
                            }
                        }

                        let (new_held, next_qc) = if node.held.is_some() {
                            if fp.did_hold {
                                (c_nh, if c_nh.is_some() { (qc + 1).min(wq_len) } else { qc })
                            } else {
                                (node.held, (qc + 1).min(wq_len))
                            }
                        } else if fp.did_hold {
                            (c_nh, (qc + 2).min(wq_len))
                        } else {
                            (None, (qc + 1).min(wq_len))
                        };

                        let in_hand2 = Self::hand_piece(new_held, next_qc, world_q);
                        let avail2 = Self::avail_mask_from_q(new_held, next_qc, world_q, end_bag);
                        let sc = (np as i64) * 100
                            + Self::eval_endgame_state(&b2, rem2, in_hand2, avail2, end_w, cfg);
                        evals += 1;

                        let out_node = BeamNode {
                            board: b2,
                            held: new_held,
                            q_cursor: next_qc as u8,
                            rem_garbage: rem2,
                            nds_used: 0,
                            no_g_moves: np as u8,
                            first_idx: 0,
                            score: sc,
                        };
                        if ds > 0 {
                            let nds = (ds_cur + ds as usize).min(target_ds);
                            if sc < best_next_ds_sc {
                                best_next_ds_sc = sc;
                            }
                            buckets[nds].push(out_node);
                        } else if z_sub < z_limit && (np as usize) < wq_len + 1 {
                            self.pimc_next.push(out_node);
                        }
                    }
                }

                if self.pimc_next.is_empty() {
                    self.pimc_beam.clear();
                    break;
                }
                self.pimc_next
                    .sort_unstable_by_key(|n| (n.score, n.no_g_moves));
                self.pimc_beam.clear();
                self.pimc_seen.clear();
                for i in 0..self.pimc_next.len() {
                    if self.pimc_beam.len() >= sub_w {
                        break;
                    }
                    let ch = self.pimc_next[i];
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.q_cursor as u16,
                    };
                    if self.pimc_seen.insert(key) {
                        self.pimc_beam.push(ch);
                    }
                }
            }
        }

        if let Some((wp, res_cells)) = best_win {
            ((wp as i64) * 1000 + res_cells * 2, evals)
        } else {
            (
                (wq_len as i64 + 2) * 1000
                    + (best_rem_g as i64) * 250
                    + best_fb_score.clamp(-5000, 100_000),
                evals,
            )
        }
    }

    fn solve_endgame_ds(
        &mut self,
        shtb: &ShapeTable,
        snapshot: &Snapshot,
        root_board: &FastBoard,
        rem_g0: u16,
        hold0: Option<u8>,
        q: &[u8],
        bag_mask: u8,
        crn_seed: u64,
        cfg: &BeamConfig,
    ) -> Option<BeamResult> {
        let q_len = q.len();
        let target_ds = (rem_g0 as usize).min(9);
        if target_ds == 0 || self.root_places.is_empty() {
            return None;
        }
        let end_w = Self::endgame_eval_weights();
        let n_roots = self.root_places.len();
        let cur0 = if q_len > 0 { Some(q[0]) } else { None };
        let total_known = q_len + usize::from(hold0.is_some());

        let mut buckets: [Vec<BeamNode>; 10] = Default::default();
        let mut root_best_prog = vec![i64::MAX; n_roots];
        let mut root_ds0 = vec![0u8; n_roots];
        let mut best_win: Option<(u16, i64, u16, u16)> = None; // (pieces_used, res_cells, nds, root_idx)
        let mut nodes_evaluated = 0usize;

        for (idx, &fp) in self.root_places.iter().enumerate() {
            let mut b = *root_board;
            let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (lines, ds, _) = b.place_and_sift(orient, fp.norm_i, fp.norm_j);
            root_ds0[idx] = ds;
            let rem_g = rem_g0.saturating_sub(ds as u16);
            if rem_g == 0 && b.rows < 20 {
                let res_cells: i64 = (0..b.rows as usize)
                    .map(|r| (b.data[r] & 0x3FF).count_ones() as i64)
                    .sum();
                let nds0 = lines.saturating_sub(ds) as u16;
                let better = match best_win {
                    None => true,
                    Some((wp, wc, wn, _)) => (1u16, res_cells, nds0) < (wp, wc, wn),
                };
                if better {
                    best_win = Some((1, res_cells, nds0, idx as u16));
                }
                continue;
            }
            if b.rows >= 20 {
                continue;
            }
            let (held, qc) = if hold0.is_some() {
                if fp.did_hold {
                    (cur0, if cur0.is_some() { 1 } else { 0 })
                } else {
                    (hold0, 1.min(q_len))
                }
            } else if fp.did_hold {
                (cur0, 2.min(q_len))
            } else {
                (None, 1.min(q_len))
            };
            let in_hand = Self::hand_piece(held, qc, q);
            let avail = Self::avail_mask_from_q(held, qc, q, bag_mask);
            let sc = 100 + Self::eval_endgame_state(&b, rem_g, in_hand, avail, &end_w, cfg);
            nodes_evaluated += 1;
            if sc < root_best_prog[idx] {
                root_best_prog[idx] = sc;
            }
            let ds_u = (ds as usize).min(target_ds);
            buckets[ds_u].push(BeamNode {
                board: b,
                held,
                q_cursor: qc as u8,
                rem_garbage: rem_g,
                nds_used: lines.saturating_sub(ds) as u16,
                no_g_moves: 1,
                first_idx: idx as u16,
                score: sc,
            });
        }

        // Step 1: Exact DS-bucketed BFS over known pieces (hold + previews)
        if best_win.map_or(true, |(wp, _, _, _)| wp > 1) {
            let end_bw = 320usize;
            let end_sub_w = 240usize;
            let per_root_cap = 24usize;
            let z_limit = 4usize;

            for ds_cur in 0..target_ds {
                let mut bucket = std::mem::take(&mut buckets[ds_cur]);
                if bucket.is_empty() {
                    continue;
                }
                bucket.sort_unstable_by_key(|n| (n.score, n.no_g_moves, n.first_idx));

                self.cur_beam.clear();
                self.seen.clear();
                self.root_counts.clear();
                self.root_counts.resize(n_roots, 0);

                for &ch in &bucket {
                    if self.cur_beam.len() >= end_bw {
                        break;
                    }
                    if let Some((wp, _, _, _)) = best_win {
                        if ch.no_g_moves as u16 >= wp {
                            continue;
                        }
                    }
                    if self.root_counts[ch.first_idx as usize] >= per_root_cap {
                        continue;
                    }
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.q_cursor as u16,
                    };
                    if self.seen.insert(key) {
                        self.root_counts[ch.first_idx as usize] += 1;
                        self.cur_beam.push(ch);
                    }
                }
                if self.cur_beam.len() < end_bw {
                    for &ch in &bucket {
                        if self.cur_beam.len() >= end_bw {
                            break;
                        }
                        if let Some((wp, _, _, _)) = best_win {
                            if ch.no_g_moves as u16 >= wp {
                                continue;
                            }
                        }
                        let key = DedupKey {
                            board: ch.board,
                            held: ch.held,
                            rem_garbage: ch.q_cursor as u16,
                        };
                        if self.seen.insert(key) {
                            self.cur_beam.push(ch);
                        }
                    }
                }

                let mut best_next_ds_sc = i64::MAX;
                for z_sub in 0..=z_limit {
                    if self.cur_beam.is_empty() {
                        break;
                    }
                    if z_sub > 0
                        && best_next_ds_sc != i64::MAX
                        && self.cur_beam[0].score > best_next_ds_sc + 700
                    {
                        break;
                    }
                    self.children.clear();

                    for ni in 0..self.cur_beam.len() {
                        let node = self.cur_beam[ni];
                        if node.rem_garbage == 0 {
                            continue;
                        }
                        let np = (node.no_g_moves as u16) + 1;
                        if let Some((wp, _, _, _)) = best_win {
                            if np > wp {
                                continue;
                            }
                        }
                        let qc = node.q_cursor as usize;
                        let (c_nh, c_h) = if node.held.is_some() {
                            let c1 = if qc < q_len { Some(q[qc]) } else { None };
                            (c1, node.held)
                        } else {
                            let c1 = if qc < q_len { Some(q[qc]) } else { None };
                            let c2 = if qc + 1 < q_len { Some(q[qc + 1]) } else { None };
                            (c1, c2)
                        };
                        if c_nh.is_none() && c_h.is_none() {
                            continue;
                        }

                        self.pgen.generate_for_state(
                            &self.fst,
                            &node.board,
                            c_nh,
                            c_h,
                            &mut self.tmp_places,
                        );

                        for &fp in &self.tmp_places {
                            let mut b = node.board;
                            let orient =
                                &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                            let (lines, ds, _) = b.place_and_sift(orient, fp.norm_i, fp.norm_j);
                            let rem_g = node.rem_garbage.saturating_sub(ds as u16);
                            let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);

                            if rem_g == 0 && b.rows < 20 {
                                let res_cells: i64 = (0..b.rows as usize)
                                    .map(|r| (b.data[r] & 0x3FF).count_ones() as i64)
                                    .sum();
                                let better = match best_win {
                                    None => true,
                                    Some((wp, wc, wn, _)) => {
                                        (np, res_cells, nds_new) < (wp, wc, wn)
                                    }
                                };
                                if better {
                                    best_win = Some((np, res_cells, nds_new, node.first_idx));
                                }
                                continue;
                            }
                            if b.rows >= 20 {
                                continue;
                            }
                            if let Some((wp, _, _, _)) = best_win {
                                if np >= wp {
                                    continue;
                                }
                            }

                            let (held, next_qc) = if node.held.is_some() {
                                if fp.did_hold {
                                    (c_nh, if c_nh.is_some() { (qc + 1).min(q_len) } else { qc })
                                } else {
                                    (node.held, (qc + 1).min(q_len))
                                }
                            } else if fp.did_hold {
                                (c_nh, (qc + 2).min(q_len))
                            } else {
                                (None, (qc + 1).min(q_len))
                            };

                            let in_hand = Self::hand_piece(held, next_qc, q);
                            let avail = Self::avail_mask_from_q(held, next_qc, q, bag_mask);
                            let sc = (np as i64) * 100
                                + Self::eval_endgame_state(&b, rem_g, in_hand, avail, &end_w, cfg);
                            nodes_evaluated += 1;

                            let ri = node.first_idx as usize;
                            if sc < root_best_prog[ri] {
                                root_best_prog[ri] = sc;
                            }

                            let out_node = BeamNode {
                                board: b,
                                held,
                                q_cursor: next_qc as u8,
                                rem_garbage: rem_g,
                                nds_used: nds_new,
                                no_g_moves: np as u8,
                                first_idx: node.first_idx,
                                score: sc,
                            };
                            if ds > 0 {
                                let nds = (ds_cur + ds as usize).min(target_ds);
                                if sc < best_next_ds_sc {
                                    best_next_ds_sc = sc;
                                }
                                buckets[nds].push(out_node);
                            } else if z_sub < z_limit {
                                self.children.push(out_node);
                            }
                        }
                    }

                    if self.children.is_empty() {
                        self.cur_beam.clear();
                        break;
                    }
                    self.children
                        .sort_unstable_by_key(|n| (n.score, n.no_g_moves, n.first_idx));
                    self.cur_beam.clear();
                    self.seen.clear();
                    for i in 0..self.children.len() {
                        if self.cur_beam.len() >= end_sub_w {
                            break;
                        }
                        let ch = self.children[i];
                        let key = DedupKey {
                            board: ch.board,
                            held: ch.held,
                            rem_garbage: ch.q_cursor as u16,
                        };
                        if self.seen.insert(key) {
                            self.cur_beam.push(ch);
                        }
                    }
                }
            }
        }

        if let Some((wp, res_cells, _, win_ri)) = best_win {
            let fp = self.root_places[win_ri as usize];
            if let Some(inputs) = self.build_inputs(shtb, &snapshot.matrix, fp) {
                let rating = -30_000_000 + (wp as i64) * 200 + res_cells;
                self.last_top.clear();
                self.last_top_leaves.clear();
                let c = idx_to_color(fp.color_idx as usize).as_char();
                self.last_top
                    .push((c, fp.norm_i, fp.norm_j, fp.tf.2 as u8, fp.did_hold, rating));
                return Some(BeamResult {
                    best_place: fp,
                    inputs,
                    rating,
                    nodes_evaluated,
                });
            }
        }

        // Step 2: Not finishable within known queue -> CRN bag-stratified DS endgame solver
        let mut root_order: Vec<(u16, i64)> = (0..n_roots)
            .filter(|&ri| root_best_prog[ri] != i64::MAX)
            .map(|ri| (ri as u16, root_best_prog[ri]))
            .collect();
        if root_order.is_empty() {
            return None;
        }
        root_order.sort_unstable_by_key(|&(ri, sc)| (sc, ri));

        let mut cand_roots: Vec<u16> = Vec::with_capacity(12);
        let mut has_0ds = false;
        let mut has_ds1 = false;
        for &(ri, _) in root_order.iter().take(10) {
            cand_roots.push(ri);
            if root_ds0[ri as usize] == 0 {
                has_0ds = true;
            } else {
                has_ds1 = true;
            }
        }
        if !has_0ds || !has_ds1 {
            for &(ri, _) in root_order.iter().skip(10) {
                let ds0 = root_ds0[ri as usize];
                if !has_0ds && ds0 == 0 {
                    cand_roots.push(ri);
                    has_0ds = true;
                } else if !has_ds1 && ds0 > 0 {
                    cand_roots.push(ri);
                    has_ds1 = true;
                }
                if has_0ds && has_ds1 {
                    break;
                }
            }
        }

        let eff_mask = if bag_mask == 0 { 0x7F } else { bag_mask };
        let mut bag_bits = [0u8; 7];
        let mut bag_n = 0usize;
        let mut bm = eff_mask;
        while bm != 0 {
            bag_bits[bag_n] = bm.trailing_zeros() as u8;
            bag_n += 1;
            bm &= bm - 1;
        }
        let mut shuffle_rng = crn_seed ^ 0xA0761D6478BD642F;
        for i in (1..bag_n).rev() {
            shuffle_rng = shuffle_rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((shuffle_rng >> 32) as usize) % (i + 1);
            bag_bits.swap(i, j);
        }

        let w_cnt = if bag_n <= 2 { 6 } else { 10 };
        let need_q_len = (rem_g0 as usize + 8).clamp(total_known + 3, 15).min(16);
        let mut world_qs = [[0u8; 16]; 12];
        let mut world_end_bags = [0x7Fu8; 12];
        for w in 0..w_cnt {
            for i in 0..q_len {
                world_qs[w][i] = q[i];
            }
            let mut bag = eff_mask;
            let mut w_rng = crn_seed
                ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                ^ 0xBF58476D1CE4E5B9;
            if q_len < need_q_len {
                if bag_n == 2 {
                    let first_i = w % 2;
                    world_qs[w][q_len] = bag_bits[first_i];
                    if q_len + 1 < need_q_len {
                        world_qs[w][q_len + 1] = bag_bits[1 - first_i];
                    }
                    bag = 0x7F;
                    for step in (q_len + 2)..need_q_len {
                        world_qs[w][step] = Self::draw_from_bag(&mut bag, &mut w_rng);
                    }
                } else {
                    let p0 = bag_bits[w % bag_n.max(1)];
                    world_qs[w][q_len] = p0;
                    bag &= !(1u8 << p0);
                    if bag == 0 {
                        bag = 0x7F;
                    }
                    for step in (q_len + 1)..need_q_len {
                        world_qs[w][step] = Self::draw_from_bag(&mut bag, &mut w_rng);
                    }
                }
            }
            world_end_bags[w] = bag;
        }

        let mut scored_roots: Vec<(u16, i64)> = Vec::with_capacity(cand_roots.len());
        let mut w_scores = [0i64; 12];
        for &ri in &cand_roots {
            let fp = self.root_places[ri as usize];
            let mut sum_w: i64 = 0;
            for w in 0..w_cnt {
                let (w_sc, evals) = self.endgame_world_ds(
                    root_board,
                    hold0,
                    cur0,
                    q_len,
                    rem_g0,
                    fp,
                    &world_qs[w][..need_q_len],
                    world_end_bags[w],
                    &end_w,
                    cfg,
                );
                nodes_evaluated += evals;
                w_scores[w] = w_sc;
                sum_w += w_sc;
            }
            let mean_sc = sum_w / (w_cnt as i64);
            let slice = &mut w_scores[..w_cnt];
            slice.sort_unstable();
            let tail_k = ((w_cnt + 2) / 3).max(1);
            let tail_sum: i64 = slice[(w_cnt - tail_k)..].iter().sum();
            let cvar_sc = tail_sum / (tail_k as i64);
            let comb_sc = (mean_sc * 70 + cvar_sc * 30) / 100;
            scored_roots.push((ri, comb_sc));
        }
        scored_roots.sort_unstable_by_key(|&(ri, sc)| (sc, ri));

        self.last_top.clear();
        self.last_top_leaves.clear();
        for &(ri, sc) in scored_roots.iter().take(10) {
            let fp = self.root_places[ri as usize];
            let c = idx_to_color(fp.color_idx as usize).as_char();
            self.last_top
                .push((c, fp.norm_i, fp.norm_j, fp.tf.2 as u8, fp.did_hold, -20_000_000 + sc));
        }

        for &(ri, sc) in &scored_roots {
            let fp = self.root_places[ri as usize];
            if let Some(inputs) = self.build_inputs(shtb, &snapshot.matrix, fp) {
                return Some(BeamResult {
                    best_place: fp,
                    inputs,
                    rating: -20_000_000 + sc,
                    nodes_evaluated,
                });
            }
        }

        None
    }

    fn endgame_rollout_crn(
        &mut self,
        board: FastBoard,
        in_hand_opt: Option<u8>,
        rem_g: u16,
        start_bag_mask: u8,
        crn_rng_seed: u64,
        horizon: usize,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        if rem_g == 0 {
            let res_cells: i64 = (0..board.rows as usize)
                .map(|r| (board.data[r] & 0x3FF).count_ones() as i64)
                .sum();
            return (
                if board.rows < 20 {
                    -20_000_000 + res_cells
                } else {
                    5_000_000
                },
                0,
            );
        }
        let eff_mask = if start_bag_mask == 0 { 0x7F } else { start_bag_mask };
        let mut bag_bits = [0u8; 7];
        let mut bag_n = 0usize;
        let mut bm = eff_mask;
        while bm != 0 {
            bag_bits[bag_n] = bm.trailing_zeros() as u8;
            bag_n += 1;
            bm &= bm - 1;
        }
        let h = horizon.clamp(1, 16);
        let mult = if bag_n <= 2 { 2 } else { 1 };
        let w_cnt = (bag_n.max(1) * mult).min(8);
        let end_beam_w = if rem_g <= 5 { 56usize } else { 40usize };
        let mut evals = 0usize;
        let mut sum_w: i64 = 0;

        for w in 0..w_cnt {
            let mut bag = eff_mask;
            let mut rng = crn_rng_seed
                ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                ^ 0xA24BAED4963EE407;
            let p0 = bag_bits[w % bag_n];
            bag &= !(1u8 << p0);
            if bag == 0 {
                bag = 0x7F;
            }
            let init_hand = match in_hand_opt {
                Some(ih) => ih,
                None => p0,
            };
            let mut wq = [0u8; 16];
            let mut w_bags = [0x7Fu8; 16];
            if in_hand_opt.is_some() {
                wq[0] = p0;
                w_bags[0] = bag;
                for s in 1..h {
                    wq[s] = Self::draw_from_bag(&mut bag, &mut rng);
                    w_bags[s] = bag;
                }
            } else {
                for s in 0..h {
                    wq[s] = Self::draw_from_bag(&mut bag, &mut rng);
                    w_bags[s] = bag;
                }
            }

            self.pimc_beam.clear();
            self.pimc_beam.push(BeamNode {
                board,
                held: Some(init_hand),
                q_cursor: 0,
                rem_garbage: rem_g,
                nds_used: 0,
                no_g_moves: 0,
                first_idx: 0,
                score: 0,
            });
            let mut best_done = i64::MAX;

            for step in 0..h {
                if self.pimc_beam.is_empty() {
                    break;
                }
                let next_p = wq[step];
                let step_bag = w_bags[step];
                self.pimc_next.clear();

                for ni in 0..self.pimc_beam.len() {
                    let node = self.pimc_beam[ni];
                    if node.rem_garbage == 0 {
                        continue;
                    }
                    let cur_h = node.held.unwrap_or(init_hand);
                    self.pgen.generate_for_state(
                        &self.fst,
                        &node.board,
                        Some(cur_h),
                        Some(next_p),
                        &mut self.roll_places,
                    );
                    for &fp in &self.roll_places {
                        let mut b2 = node.board;
                        let orient =
                            &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                        let rem2 = node.rem_garbage.saturating_sub(ds as u16);
                        let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);
                        if rem2 == 0 && b2.rows < 20 {
                            let res_cells: i64 = (0..b2.rows as usize)
                                .map(|r| (b2.data[r] & 0x3FF).count_ones() as i64)
                                .sum();
                            let done_sc = ((step as i64) + 1) * 200 + res_cells;
                            if done_sc < best_done {
                                best_done = done_sc;
                            }
                            continue;
                        }
                        let new_hand = if fp.color_idx == next_p { cur_h } else { next_p };
                        let sc = Self::eval_state_ex(&b2, rem2, Some(new_hand), step_bag, cfg, false)
                            + (nds_new as i64) * cfg.nds_pen;
                        evals += 1;
                        self.pimc_next.push(BeamNode {
                            board: b2,
                            held: Some(new_hand),
                            q_cursor: 0,
                            rem_garbage: rem2,
                            nds_used: nds_new,
                            no_g_moves: 0,
                            first_idx: 0,
                            score: sc,
                        });
                    }
                }

                if best_done != i64::MAX {
                    break;
                }
                if self.pimc_next.is_empty() {
                    self.pimc_beam.clear();
                    break;
                }
                self.pimc_next.sort_unstable_by_key(|n| n.score);
                self.pimc_beam.clear();
                self.pimc_seen.clear();
                for ni in 0..self.pimc_next.len() {
                    if self.pimc_beam.len() >= end_beam_w {
                        break;
                    }
                    let ch = self.pimc_next[ni];
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.rem_garbage,
                    };
                    if self.pimc_seen.insert(key) {
                        self.pimc_beam.push(ch);
                    }
                }
            }

            let w_cost = if best_done != i64::MAX {
                best_done
            } else if let Some(top) = self.pimc_beam.first() {
                50_000 + (top.rem_garbage as i64) * 300 + top.score.clamp(-30_000, 30_000)
            } else {
                1_000_000
            };
            sum_w += w_cost;
        }

        (-20_000_000 + (sum_w / (w_cnt as i64)), evals)
    }

    #[inline]
    fn avail_mask_from_q(held: Option<u8>, q_cursor: usize, q: &[u8], bag_mask: u8) -> u8 {
        let start = if held.is_some() { q_cursor } else { q_cursor + 1 };
        if start >= q.len() {
            return bag_mask;
        }
        let end = q.len().min(start + 3);
        let mut m = 0u8;
        for &p in &q[start..end] {
            m |= 1u8 << p;
        }
        if q.len() - start < 2 {
            m |= bag_mask;
        }
        m
    }

    #[inline]
    fn hand_piece(held: Option<u8>, q_cursor: usize, q: &[u8]) -> Option<u8> {
        if held.is_some() {
            held
        } else {
            q.get(q_cursor).copied()
        }
    }

    #[inline]
    fn draw_from_bag(mask: &mut u8, rng: &mut u64) -> u8 {
        if *mask == 0 {
            *mask = 0x7F;
        }
        let cnt = mask.count_ones();
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut pick = ((*rng >> 32) as u32) % cnt;
        let mut m = *mask;
        while m != 0 {
            let p = m.trailing_zeros() as u8;
            if pick == 0 {
                *mask &= !(1u8 << p);
                if *mask == 0 {
                    *mask = 0x7F;
                }
                return p;
            }
            pick -= 1;
            m &= m - 1;
        }
        0
    }

    fn rollout_greedy_crn(
        &mut self,
        mut board: FastBoard,
        mut in_hand: u8,
        mut rem_g: u16,
        mut ng: u8,
        start_bag_mask: u8,
        crn_rng_seed: u64,
        horizon: usize,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        let mut bag = if start_bag_mask == 0 { 0x7F } else { start_bag_mask };
        let mut rng = crn_rng_seed;
        if cfg.fog_spawn {
            board.materialize_fog_holes(&mut rng);
        }
        let mut evals = 0usize;

        for step in 0..horizon {
            if rem_g == 0 {
                return (-15_000_000 + (step as i64) * 100 + (board.rows as i64) * 5, evals);
            }
            if cfg.simulate_cheese_spawn || cfg.fog_spawn {
                // handled after step
            } else if cfg.rollout_spawn_g0 && board.garbage_rows == 0 {
                if !board.spawn_cheese_to(rem_g, 4, &mut rng) {
                    return (5_000_000, evals);
                }
            }
            ng = ng.saturating_add(u8::from(board.garbage_rows == 0 && rem_g > 0));
            let ng_bonus = cfg.no_g_credit * (ng as i64);

            let next_p = Self::draw_from_bag(&mut bag, &mut rng);
            self.pgen.generate_for_state(
                &self.fst,
                &board,
                Some(in_hand),
                Some(next_p),
                &mut self.roll_places,
            );
            let mut best_sc = i64::MAX;
            let mut best_state: Option<(FastBoard, u8, u16, u8)> = None;
            for &fp in &self.roll_places {
                let mut b2 = board;
                let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                let rem2 = rem_g.saturating_sub(ds as u16);
                let new_hand = if fp.color_idx == next_p { in_hand } else { next_p };
                let sc = Self::eval_state(&b2, rem2, Some(new_hand), bag, cfg) - ng_bonus;
                evals += 1;
                if sc < best_sc {
                    best_sc = sc;
                    best_state = Some((b2, new_hand, rem2, lines));
                }
            }
            match best_state {
                Some((mut b2, nh, r2, lines)) => {
                    if r2 > 0 {
                        if cfg.simulate_cheese_spawn || cfg.fog_spawn {
                            if !b2.spawn_cheese_rows(r2, lines, &mut rng) {
                                return (5_000_000, evals);
                            }
                        }
                    } else if b2.rows < 20 {
                        return (
                            -15_000_000 + ((step as i64) + 1) * 100 + (b2.rows as i64) * 5,
                            evals,
                        );
                    }
                    board = b2;
                    in_hand = nh;
                    rem_g = r2;
                }
                None => return (5_000_000, evals),
            }
        }
        (
            Self::eval_leaf_state(&board, rem_g, Some(in_hand), bag, cfg)
                - cfg.no_g_credit * (ng as i64),
            evals,
        )
    }

    fn rollout_7bag(
        &mut self,
        board: FastBoard,
        in_hand: u8,
        rem_g: u16,
        no_g_moves: u8,
        bag_mask: u8,
        crn_seed: u64,
        horizon: usize,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        if rem_g == 0 {
            return (-15_000_000 + (board.rows as i64) * 5, 0);
        }
        let mut total_best: i64 = 0;
        let mut bag_count: i64 = 0;
        let mut evals: usize = 0;
        let mut mask = bag_mask;
        let samples = cfg.rollout_samples.max(1);
        let ng_next = no_g_moves.saturating_add(u8::from(board.garbage_rows == 0 && rem_g > 0));
        let ng_bonus = cfg.no_g_credit * (ng_next as i64);

        while mask != 0 {
            let next_p = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            let rem_after_p = {
                let r = bag_mask & !(1u8 << next_p);
                if r == 0 { 0x7F } else { r }
            };

            self.pgen.generate_for_state(
                &self.fst,
                &board,
                Some(in_hand),
                Some(next_p),
                &mut self.tmp_places,
            );

            let mut best_for_p = i64::MAX;
            let mut second_for_p = i64::MAX;
            let mut best1: Option<(FastBoard, u8, u16, u8)> = None;
            let mut best2: Option<(FastBoard, u8, u16, u8)> = None;
            for &fp in &self.tmp_places {
                let mut b2 = board;
                let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                let rem2 = rem_g.saturating_sub(ds as u16);
                let new_hand = if fp.color_idx == next_p {
                    in_hand
                } else {
                    next_p
                };
                let sc = if horizon == 0 {
                    if rem2 == 0 && b2.rows < 20 {
                        -15_000_000 + (b2.rows as i64) * 5
                    } else {
                        let ok_spawn = if rem2 > 0 && (cfg.simulate_cheese_spawn || cfg.fog_spawn) {
                            let mut spawn_rng = crn_seed
                                ^ (next_p as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)
                                ^ 0x123456789ABCDEF;
                            if cfg.fog_spawn {
                                b2.materialize_fog_holes(&mut spawn_rng);
                            }
                            b2.spawn_cheese_rows(rem2, lines, &mut spawn_rng)
                        } else {
                            true
                        };
                        if !ok_spawn {
                            5_000_000
                        } else {
                            Self::eval_leaf_state(&b2, rem2, Some(new_hand), rem_after_p, cfg)
                                - ng_bonus
                        }
                    }
                } else {
                    Self::eval_state(&b2, rem2, Some(new_hand), rem_after_p, cfg) - ng_bonus
                };
                evals += 1;
                if sc < best_for_p {
                    second_for_p = best_for_p;
                    best2 = best1;
                    best_for_p = sc;
                    if horizon > 0 {
                        best1 = Some((b2, new_hand, rem2, lines));
                    }
                } else if horizon > 0 && sc < second_for_p {
                    second_for_p = sc;
                    best2 = Some((b2, new_hand, rem2, lines));
                }
            }
            if best_for_p == i64::MAX {
                best_for_p = 500_000;
            } else if horizon > 0 {
                let rem_mask = bag_mask & !(1u8 << next_p);
                let mut best_deep = i64::MAX;
                for (b7, h7, r7, lines7) in best1.into_iter().chain(best2) {
                    let deep_val = if r7 == 0 && b7.rows < 20 {
                        -15_000_000 + (b7.rows as i64) * 5
                    } else {
                        let mut sum_s: i64 = 0;
                        let mut valid_s: i64 = 0;
                        for s in 0..samples {
                            let s_seed = crn_seed
                                ^ (next_p as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)
                                ^ (s as u64 + 1).wrapping_mul(0xBF58476D1CE4E5B9);
                            let mut b_start = b7;
                            let mut spawn_rng = s_seed ^ 0x123456789ABCDEF;
                            if cfg.fog_spawn {
                                b_start.materialize_fog_holes(&mut spawn_rng);
                            }
                            if cfg.simulate_cheese_spawn || cfg.fog_spawn {
                                if !b_start.spawn_cheese_rows(r7, lines7, &mut spawn_rng) {
                                    sum_s += 5_000_000;
                                    valid_s += 1;
                                    continue;
                                }
                            } else if cfg.rollout_spawn_g0 && b_start.garbage_rows == 0 && r7 > 0 {
                                if !b_start.spawn_cheese_to(r7, 4, &mut spawn_rng) {
                                    sum_s += 5_000_000;
                                    valid_s += 1;
                                    continue;
                                }
                            }
                            let (r_sc, r_ev) = self.rollout_greedy_crn(
                                b_start,
                                h7,
                                r7,
                                ng_next,
                                rem_mask,
                                s_seed,
                                horizon,
                                cfg,
                            );
                            evals += r_ev;
                            sum_s += r_sc;
                            valid_s += 1;
                        }
                        if valid_s > 0 { sum_s / valid_s } else { best_for_p }
                    };
                    if deep_val < best_deep {
                        best_deep = deep_val;
                    }
                }
                if best_deep != i64::MAX {
                    best_for_p = best_deep;
                }
            }
            total_best += best_for_p;
            bag_count += 1;
        }

        if bag_count == 0 {
            (
                Self::eval_leaf_state(&board, rem_g, Some(in_hand), bag_mask, cfg)
                    - cfg.no_g_credit * (no_g_moves as i64),
                evals,
            )
        } else {
            (total_best / bag_count, evals)
        }
    }

    fn pimc_eval_root(
        &mut self,
        seeds: &[BeamNode],
        q: &[u8],
        world_seq: &[u8],
        spawn_seed: u64,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        self.pimc_beam.clear();
        self.pimc_seen.clear();
        let mut best_done = i64::MAX;
        let mut evals = 0usize;

        for &s in seeds {
            if s.rem_garbage == 0 && s.board.rows < 20 {
                best_done = best_done.min(-15_000_000 + (s.board.rows as i64) * 5);
                continue;
            }
            let hc = Self::hand_piece(s.held, s.q_cursor as usize, q);
            let mut n = s;
            n.held = hc;
            let mut mat_rng = spawn_seed ^ 0x9E3779B97F4A7C15;
            n.board.materialize_fog_holes(&mut mat_rng);
            let key = DedupKey {
                board: n.board,
                held: n.held,
                rem_garbage: n.rem_garbage,
            };
            if self.pimc_seen.insert(key) {
                self.pimc_beam.push(n);
            }
        }
        if best_done != i64::MAX && self.pimc_beam.is_empty() {
            return (best_done, evals);
        }

        let width = cfg.pimc_width.max(4);
        for (step, &cur_p) in world_seq.iter().enumerate() {
            if self.pimc_beam.is_empty() {
                break;
            }
            let mut step_avail = 0u8;
            for &np in &world_seq[(step + 1)..] {
                step_avail |= 1u8 << np;
            }
            if step + 1 >= world_seq.len() {
                step_avail = 0x7F;
            }
            self.pimc_next.clear();
            let step_rng_base =
                spawn_seed ^ ((step as u64) + 1).wrapping_mul(0x517CC1B727220A95);

            for i in 0..self.pimc_beam.len() {
                let mut node = self.pimc_beam[i];
                if node.rem_garbage == 0 {
                    continue;
                }
                if cfg.pimc_spawn
                    && (node.board.garbage_rows == 0
                        || (step == 0 && (node.board.garbage_rows as usize) < 4))
                {
                    let mut r_pre = step_rng_base ^ 0xA5A5A5A5A5A5A5A5;
                    if !node.board.spawn_cheese_to(node.rem_garbage, 4, &mut r_pre) {
                        continue;
                    }
                }
                let ng = node
                    .no_g_moves
                    .saturating_add(u8::from(node.board.garbage_rows == 0 && node.rem_garbage > 0));
                let ng_bonus = cfg.no_g_credit * (ng as i64);

                self.pgen.generate_for_state(
                    &self.fst,
                    &node.board,
                    Some(cur_p),
                    node.held,
                    &mut self.tmp_places,
                );
                for &fp in &self.tmp_places {
                    let mut b2 = node.board;
                    let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                    let rem2 = node.rem_garbage.saturating_sub(ds as u16);
                    let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);
                    let new_held = if fp.color_idx == cur_p {
                        node.held
                    } else {
                        Some(cur_p)
                    };
                    if cfg.pimc_spawn && rem2 > 0 {
                        let mut r_post = step_rng_base;
                        if !b2.spawn_cheese_rows(rem2, lines, &mut r_post) {
                            continue;
                        }
                    }
                    if rem2 == 0 && b2.rows < 20 {
                        let g_sc = -15_000_000 + ((step as i64) + 1) * 100 + (b2.rows as i64) * 5;
                        if g_sc < best_done {
                            best_done = g_sc;
                        }
                    }
                    let sc = Self::eval_state(&b2, rem2, new_held, step_avail, cfg)
                        + (nds_new as i64) * cfg.nds_pen
                        - ng_bonus;
                    evals += 1;
                    self.pimc_next.push(BeamNode {
                        board: b2,
                        held: new_held,
                        q_cursor: node.q_cursor,
                        rem_garbage: rem2,
                        nds_used: nds_new,
                        no_g_moves: ng,
                        first_idx: node.first_idx,
                        score: sc,
                    });
                }
            }

            if self.pimc_next.is_empty() {
                self.pimc_beam.clear();
                break;
            }
            self.pimc_next.sort_unstable_by_key(|n| n.score);
            self.pimc_beam.clear();
            self.pimc_seen.clear();
            for i in 0..self.pimc_next.len() {
                if self.pimc_beam.len() >= width {
                    break;
                }
                let ch = self.pimc_next[i];
                let key = DedupKey {
                    board: ch.board,
                    held: ch.held,
                    rem_garbage: ch.rem_garbage,
                };
                if self.pimc_seen.insert(key) {
                    self.pimc_beam.push(ch);
                }
            }
        }

        let beam_best = self.pimc_beam.first().map_or(5_000_000, |n| n.score);
        (best_done.min(beam_best), evals)
    }

    #[inline]
    fn spawn_cheese_from_stream(
        b: &mut FastBoard,
        rem_g: u16,
        lines_cleared: u8,
        steady_g4: bool,
        unspawned_0: usize,
        holes: &[u16],
    ) -> bool {
        let target_g: usize = if steady_g4 || lines_cleared > 0 { 4 } else { 9 };
        let g = b.garbage_rows as usize;
        let unspawned = (rem_g as usize).saturating_sub(g);
        let num = target_g.saturating_sub(g).min(unspawned);
        if num == 0 {
            return true;
        }
        let old_rows = b.rows as usize;
        if old_rows + num >= 32 {
            return false;
        }
        let spawned_offset = unspawned_0.saturating_sub(unspawned);
        if spawned_offset + num > holes.len() {
            return false;
        }
        for r in (0..old_rows).rev() {
            b.data[r + num] = b.data[r];
        }
        for k in 0..num {
            let hole = holes[spawned_offset + k];
            let dst_r = num - 1 - k;
            b.data[dst_r] = 0xFC00 | (0x3FF & !(1u16 << hole));
        }
        b.rows = (old_rows + num) as u8;
        b.garbage_rows = (g + num) as u8;
        true
    }

    fn root_pimc_eval_world_ds(
        &mut self,
        root_board: &FastBoard,
        hold0: Option<u8>,
        cur0: Option<u8>,
        q_len: usize,
        rem_g0: u16,
        unspawned_0: usize,
        root_fp: FastPlace,
        world_q: &[u8],
        world_bags: &[u8],
        end_bag: u8,
        world_holes: &[u16],
        horizon: usize,
        width: usize,
        allow_rollout: bool,
        w_seed: u64,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        let target_ds = (if allow_rollout {
            cfg.root_pimc_ds_target
        } else {
            cfg.root_pimc_ds_target.min(2)
        })
        .clamp(1, 24)
        .min(rem_g0 as usize);

        let mut b0 = *root_board;
        let orient0 = &self.fst.shapes[root_fp.color_idx as usize].orients[root_fp.tf.2 as usize];
        let (lines0, ds0, _) = b0.place_and_sift(orient0, root_fp.norm_i, root_fp.norm_j);
        let rem0 = rem_g0.saturating_sub(ds0 as u16);
        if rem0 == 0 && b0.rows < 20 {
            return (-15_000_000 + 100 + (b0.rows as i64) * 5, 1);
        }
        if rem0 > 0
            && !Self::spawn_cheese_from_stream(
                &mut b0,
                rem0,
                lines0,
                cfg.root_pimc_steady_g4,
                unspawned_0,
                world_holes,
            )
        {
            return (5_000_000, 1);
        }

        let (held0, qc0) = if hold0.is_some() {
            if root_fp.did_hold {
                (cur0, if cur0.is_some() { 1 } else { 0 })
            } else {
                (hold0, 1.min(q_len))
            }
        } else if root_fp.did_hold {
            (cur0, 2.min(q_len))
        } else {
            (None, 1.min(q_len))
        };

        let nds0 = lines0.saturating_sub(ds0) as u16;
        let ng0 = u8::from(root_board.garbage_rows == 0 && rem_g0 > 0);
        let in_hand0 = Self::hand_piece(held0, qc0, world_q);
        let avail0 = Self::avail_mask_from_q(held0, qc0, world_q, end_bag);
        let sc0 = 100
            + (nds0 as i64) * cfg.nds_pen
            + Self::eval_state(&b0, rem0, in_hand0, avail0, cfg)
            - cfg.no_g_credit * (ng0 as i64);

        let ds0_u = (ds0 as usize).min(target_ds);
        let mut buckets: Vec<Vec<BeamNode>> = vec![Vec::new(); target_ds + 1];
        buckets[ds0_u].push(BeamNode {
            board: b0,
            held: held0,
            q_cursor: qc0 as u8,
            rem_garbage: rem0,
            nds_used: nds0,
            no_g_moves: ng0,
            first_idx: 1, // stores pieces_used
            score: sc0,
        });

        let mut evals = 1usize;
        let mut best_done = i64::MAX;
        let mut best_fallback = i64::MAX;
        let mut best_fallback_node: Option<(BeamNode, usize)> = None;
        let width = width.max(4);
        let sub_width = (width * 2 / 3).max(5);
        let wq_len = world_q.len();
        let z_limit = if allow_rollout {
            (horizon / 3).clamp(3, 5)
        } else {
            2
        };
        let max_pieces = wq_len.saturating_sub(1).min(target_ds * 2 + 10).max(3);

        for ds_cur in ds0_u..target_ds {
            let mut bucket = std::mem::take(&mut buckets[ds_cur]);
            if bucket.is_empty() {
                continue;
            }
            bucket.sort_unstable_by_key(|n| (n.score, n.first_idx));
            let fb = bucket[0].score + ((target_ds - ds_cur) as i64) * 350;
            if fb < best_fallback {
                best_fallback = fb;
                best_fallback_node = Some((bucket[0], ds_cur));
            }
            self.pimc_beam.clear();
            self.pimc_seen.clear();
            if width >= 16 && bucket.len() > width {
                let min_np = bucket.iter().map(|n| n.first_idx).min().unwrap_or(0);
                let mut np_cnt = [0usize; 12];
                let per_np_cap = (width / 3).max(4);
                let strat_cap = (width * 3) / 4;
                for &ch in &bucket {
                    if self.pimc_beam.len() >= strat_cap {
                        break;
                    }
                    let tier = (ch.first_idx.saturating_sub(min_np) as usize).min(11);
                    if np_cnt[tier] >= per_np_cap {
                        continue;
                    }
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.q_cursor as u16,
                    };
                    if self.pimc_seen.insert(key) {
                        np_cnt[tier] += 1;
                        self.pimc_beam.push(ch);
                    }
                }
                for ch in bucket {
                    if self.pimc_beam.len() >= width {
                        break;
                    }
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.q_cursor as u16,
                    };
                    if self.pimc_seen.insert(key) {
                        self.pimc_beam.push(ch);
                    }
                }
            } else {
                for ch in bucket {
                    if self.pimc_beam.len() >= width {
                        break;
                    }
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.q_cursor as u16,
                    };
                    if self.pimc_seen.insert(key) {
                        self.pimc_beam.push(ch);
                    }
                }
            }

            let mut best_next_ds_sc = i64::MAX;
            let eff_z_limit = z_limit;
            for z_sub in 0..=eff_z_limit {
                if self.pimc_beam.is_empty() {
                    break;
                }
                if z_sub > 0
                    && best_next_ds_sc != i64::MAX
                    && self.pimc_beam[0].score > best_next_ds_sc + 550
                {
                    break;
                }
                self.pimc_next.clear();

                for i in 0..self.pimc_beam.len() {
                    let node = self.pimc_beam[i];
                    if node.rem_garbage == 0 {
                        continue;
                    }
                    let qc = node.q_cursor as usize;
                    let (c_nh, c_h) = if node.held.is_some() {
                        let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                        (c1, node.held)
                    } else {
                        let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                        let c2 = if qc + 1 < wq_len {
                            Some(world_q[qc + 1])
                        } else {
                            None
                        };
                        (c1, c2)
                    };
                    if c_nh.is_none() && c_h.is_none() {
                        continue;
                    }

                    self.pgen
                        .generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);

                    let ng = node
                        .no_g_moves
                        .saturating_add(u8::from(node.board.garbage_rows == 0 && node.rem_garbage > 0));
                    let ng_bonus = cfg.no_g_credit * (ng as i64);
                    let np = node.first_idx + 1;

                    for &fp in &self.tmp_places {
                        let mut b2 = node.board;
                        let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                        let rem2 = node.rem_garbage.saturating_sub(ds as u16);
                        let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);

                        if rem2 == 0 && b2.rows < 20 {
                            let g_sc = -15_000_000 + (np as i64) * 100 + (b2.rows as i64) * 5;
                            if g_sc < best_done {
                                best_done = g_sc;
                            }
                            continue;
                        }

                        if rem2 > 0
                            && !Self::spawn_cheese_from_stream(
                                &mut b2,
                                rem2,
                                lines,
                                cfg.root_pimc_steady_g4,
                                unspawned_0,
                                world_holes,
                            )
                        {
                            continue;
                        }

                        let (new_held, next_qc) = if node.held.is_some() {
                            if fp.did_hold {
                                (c_nh, if c_nh.is_some() { (qc + 1).min(wq_len) } else { qc })
                            } else {
                                (node.held, (qc + 1).min(wq_len))
                            }
                        } else if fp.did_hold {
                            (c_nh, (qc + 2).min(wq_len))
                        } else {
                            (None, (qc + 1).min(wq_len))
                        };

                        let in_hand2 = Self::hand_piece(new_held, next_qc, world_q);
                        let avail2 = Self::avail_mask_from_q(new_held, next_qc, world_q, end_bag);
                        let sc = (np as i64) * 100
                            + (nds_new as i64) * cfg.nds_pen
                            + Self::eval_state(&b2, rem2, in_hand2, avail2, cfg)
                            - ng_bonus;
                        evals += 1;

                        let out_node = BeamNode {
                            board: b2,
                            held: new_held,
                            q_cursor: next_qc as u8,
                            rem_garbage: rem2,
                            nds_used: nds_new,
                            no_g_moves: ng,
                            first_idx: np,
                            score: sc,
                        };
                        if ds > 0 {
                            let nds = (ds_cur + ds as usize).min(target_ds);
                            if sc < best_next_ds_sc {
                                best_next_ds_sc = sc;
                            }
                            buckets[nds].push(out_node);
                        } else if z_sub < eff_z_limit && (np as usize) < max_pieces {
                            self.pimc_next.push(out_node);
                        }
                    }
                }

                if self.pimc_next.is_empty() {
                    self.pimc_beam.clear();
                    break;
                }
                self.pimc_next.sort_unstable_by_key(|n| (n.score, n.first_idx));
                self.pimc_beam.clear();
                self.pimc_seen.clear();
                for i in 0..self.pimc_next.len() {
                    if self.pimc_beam.len() >= sub_width {
                        break;
                    }
                    let ch = self.pimc_next[i];
                    let key = DedupKey {
                        board: ch.board,
                        held: ch.held,
                        rem_garbage: ch.q_cursor as u16,
                    };
                    if self.pimc_seen.insert(key) {
                        self.pimc_beam.push(ch);
                    }
                }
            }
        }

        if best_done != i64::MAX {
            return (best_done, evals);
        }

        if !buckets[target_ds].is_empty() {
            buckets[target_ds].sort_unstable_by_key(|n| (n.score, n.first_idx));
            if allow_rollout && cfg.rollout_top_k > 0 {
                let check_k = buckets[target_ds].len().min(2);
                let mut best_roll = i64::MAX;
                for li in 0..check_k {
                    let leaf = buckets[target_ds][li];
                    let hc = Self::hand_piece(leaf.held, leaf.q_cursor as usize, world_q);
                    let l_sc = if let Some(in_h) = hc {
                        let bag_idx = if leaf.held.is_some() {
                            (leaf.q_cursor as usize).saturating_sub(1)
                        } else {
                            leaf.q_cursor as usize
                        };
                        let l_bag = if bag_idx < world_bags.len() {
                            world_bags[bag_idx]
                        } else {
                            end_bag
                        };
                        let (r_sc, r_ev) = self.rollout_7bag(
                            leaf.board,
                            in_h,
                            leaf.rem_garbage,
                            leaf.no_g_moves,
                            l_bag,
                            w_seed,
                            0,
                            cfg,
                        );
                        evals += r_ev;
                        (leaf.first_idx as i64) * 100 + (leaf.nds_used as i64) * cfg.nds_pen + r_sc
                    } else {
                        leaf.score
                    };
                    if l_sc < best_roll {
                        best_roll = l_sc;
                    }
                }
                return (best_roll, evals);
            } else if allow_rollout && cfg.spatial_rerank_only && cfg.spatial_model.is_some() {
                self.pimc_seen.clear();
                let mut best_leaf = i64::MAX;
                let mut checked = 0usize;
                for &leaf in buckets[target_ds].iter().take(32) {
                    let key = DedupKey {
                        board: leaf.board,
                        held: leaf.held,
                        rem_garbage: leaf.q_cursor as u16,
                    };
                    if !self.pimc_seen.insert(key) {
                        continue;
                    }
                    let hc = Self::hand_piece(leaf.held, leaf.q_cursor as usize, world_q);
                    let av = Self::avail_mask_from_q(leaf.held, leaf.q_cursor as usize, world_q, end_bag);
                    evals += 1;
                    let leaf_v = Self::eval_leaf_state(&leaf.board, leaf.rem_garbage, hc, av, cfg);
                    let sc = (leaf.first_idx as i64) * 100
                        + (leaf.nds_used as i64) * cfg.nds_pen
                        + leaf_v
                        - cfg.no_g_credit * (leaf.no_g_moves as i64);
                    if sc < best_leaf {
                        best_leaf = sc;
                    }
                    checked += 1;
                    if checked >= 8 {
                        break;
                    }
                }
                // Also evaluate up to 4 fewest-piece unique leaves so low-piece clean lines aren't missed
                let mut np_checked = 0usize;
                let min_np = buckets[target_ds].iter().map(|n| n.first_idx).min().unwrap_or(0);
                for &leaf in &buckets[target_ds] {
                    if leaf.first_idx > min_np + 1 {
                        continue;
                    }
                    let key = DedupKey {
                        board: leaf.board,
                        held: leaf.held,
                        rem_garbage: leaf.q_cursor as u16,
                    };
                    if !self.pimc_seen.insert(key) {
                        continue;
                    }
                    let hc = Self::hand_piece(leaf.held, leaf.q_cursor as usize, world_q);
                    let av = Self::avail_mask_from_q(leaf.held, leaf.q_cursor as usize, world_q, end_bag);
                    evals += 1;
                    let leaf_v = Self::eval_leaf_state(&leaf.board, leaf.rem_garbage, hc, av, cfg);
                    let sc = (leaf.first_idx as i64) * 100
                        + (leaf.nds_used as i64) * cfg.nds_pen
                        + leaf_v
                        - cfg.no_g_credit * (leaf.no_g_moves as i64);
                    if sc < best_leaf {
                        best_leaf = sc;
                    }
                    np_checked += 1;
                    if np_checked >= 4 {
                        break;
                    }
                }
                return (best_leaf, evals);
            }
            return (buckets[target_ds][0].score, evals);
        }

        if let Some((fb_node, fb_ds)) = best_fallback_node {
            if allow_rollout && cfg.spatial_rerank_only && cfg.spatial_model.is_some() {
                let hc = Self::hand_piece(fb_node.held, fb_node.q_cursor as usize, world_q);
                let av = Self::avail_mask_from_q(
                    fb_node.held,
                    fb_node.q_cursor as usize,
                    world_q,
                    end_bag,
                );
                evals += 1;
                let leaf_v =
                    Self::eval_leaf_state(&fb_node.board, fb_node.rem_garbage, hc, av, cfg);
                let sc = (fb_node.first_idx as i64) * 100
                    + (fb_node.nds_used as i64) * cfg.nds_pen
                    + leaf_v
                    - cfg.no_g_credit * (fb_node.no_g_moves as i64)
                    + ((target_ds - fb_ds) as i64) * 450;
                return (sc, evals);
            }
            (best_fallback, evals)
        } else {
            (5_000_000, evals)
        }
    }

    fn root_pimc_eval_all_lockstep_resnet(
        &mut self,
        root_board: &FastBoard,
        hold0: Option<u8>,
        cur0: Option<u8>,
        q_len: usize,
        rem_g0: u16,
        unspawned_0: usize,
        root_fps: &[FastPlace],
        w_cnt: usize,
        need_q_len: usize,
        world_qs: &[[u8; 64]; 24],
        world_bags: &[[u8; 64]; 24],
        world_end_bags: &[u8; 24],
        world_holes: &[[u16; 48]; 24],
        crn_seed: u64,
        horizon: usize,
        width: usize,
        cfg: &BeamConfig,
    ) -> (Vec<i64>, usize) {
        let eval_k = root_fps.len();
        let n_slots = eval_k * w_cnt;
        let width = width.max(4);
        let keep_lim = cfg.root_pimc_mlp_rerank_k.max(width);
        let sm = cfg.spatial_model.as_ref().unwrap();
        let sm_pre = cfg.prefilter_model.as_deref().unwrap_or(sm.as_ref());
        let sock = cfg.resnet_sock.as_deref().unwrap();
        let blend_w = cfg.resnet_blend_pct.clamp(0, 100);
        let prof = prof_enabled();
        let t_lockstep_start = if prof { Some(Instant::now()) } else { None };
        let mut loc_pgen_ns = 0u64;
        let mut loc_pgen_cnt = 0u64;
        let mut loc_exp_ns = 0u64;
        let mut loc_pre_evals = 0u64;
        let mut loc_sort_ns = 0u64;
        let mut loc_pack_ns = 0u64;
        let mut loc_ipc_ns = 0u64;
        let mut loc_ipc_calls = 0u64;
        let mut loc_ipc_boards = 0u64;
        let mut loc_st2_ns = 0u64;

        let mut beams: Vec<Vec<BeamNode>> = (0..n_slots).map(|_| Vec::with_capacity(keep_lim)).collect();
        let mut done_sc: Vec<Option<i64>> = vec![None; n_slots];
        let mut best_done: Vec<i64> = vec![i64::MAX; n_slots];
        let nested_g = cfg.root_pimc_nested_groups;
        let nested_worlds =
            nested_g > 0 && w_cnt >= nested_g && w_cnt % nested_g == 0 && w_cnt / nested_g >= 2;
        let nested_active = nested_worlds && !cfg.root_pimc_nested_no_share;
        let m_inner = if nested_worlds { w_cnt / nested_g } else { 1 };
        let mut best_done_m2: Vec<HashMap<u8, i64, FxBuildHasher>> = if nested_active {
            (0..n_slots)
                .map(|_| HashMap::with_capacity_and_hasher(8, FxBuildHasher::default()))
                .collect()
        } else {
            Vec::new()
        };
        let mut slot_holes: Vec<[u16; 48]> = if nested_worlds {
            vec![[0u16; 48]; n_slots]
        } else {
            Vec::new()
        };
        let mut evals = 0usize;

        for (ai, &root_fp) in root_fps.iter().enumerate() {
            let mut b_base = *root_board;
            let orient0 = &self.fst.shapes[root_fp.color_idx as usize].orients[root_fp.tf.2 as usize];
            let (lines0, ds0, _) = b_base.place_and_sift(orient0, root_fp.norm_i, root_fp.norm_j);
            let rem0 = rem_g0.saturating_sub(ds0 as u16);
            let (held0, qc0) = if hold0.is_some() {
                if root_fp.did_hold {
                    (cur0, if cur0.is_some() { 1 } else { 0 })
                } else {
                    (hold0, 1.min(q_len))
                }
            } else if root_fp.did_hold {
                (cur0, 2.min(q_len))
            } else {
                (None, 1.min(q_len))
            };
            let nds_cur = lines0.saturating_sub(ds0) as u16;
            let ng_cur = u8::from(root_board.garbage_rows == 0 && rem_g0 > 0);
            let s0_exact = if nested_worlds && rem0 > 0 {
                let target_g0: usize = if cfg.root_pimc_steady_g4 || lines0 > 0 { 4 } else { 9 };
                let g_after0 = b_base.garbage_rows as usize;
                let unsp_after0 = (rem0 as usize).saturating_sub(g_after0);
                target_g0.saturating_sub(g_after0).min(unsp_after0).min(48)
            } else {
                0
            };
            let base_prev_h = if b_base.garbage_rows > 0 {
                let h0 = (!b_base.data[0] & 0x3FF).trailing_zeros() as u16;
                if h0 < 10 { Some(h0) } else { None }
            } else {
                None
            };

            for w in 0..w_cnt {
                let s = ai * w_cnt + w;
                if nested_worlds {
                    let g = w / m_inner;
                    let u = w % m_inner;
                    let w0 = g * m_inner;
                    slot_holes[s][..s0_exact].copy_from_slice(&world_holes[w0][..s0_exact]);
                    if u == 0 {
                        slot_holes[s][s0_exact..].copy_from_slice(&world_holes[w0][s0_exact..]);
                    } else {
                        let mut h_rng = crn_seed
                            ^ ((w as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15)
                            ^ 0x85EBCA77C2B2AE63;
                        let mut prev_h = if s0_exact > 0 {
                            slot_holes[s][s0_exact - 1]
                        } else if let Some(ph) = base_prev_h {
                            ph
                        } else {
                            h_rng = h_rng
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            ((h_rng >> 32) as u16) % 10
                        };
                        for k in s0_exact..48 {
                            h_rng = h_rng
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let off = (((h_rng >> 32) as u16) % 9) + 1;
                            prev_h = (prev_h + off) % 10;
                            slot_holes[s][k] = prev_h;
                        }
                    }
                }
                evals += 1;
                if rem0 == 0 && b_base.rows < 20 {
                    done_sc[s] = Some(-15_000_000 + 100 + (b_base.rows as i64) * 5);
                    continue;
                }
                let mut b0 = b_base;
                let holes_s: &[u16] = if nested_worlds {
                    &slot_holes[s]
                } else {
                    &world_holes[w]
                };
                if rem0 > 0
                    && !Self::spawn_cheese_from_stream(
                        &mut b0,
                        rem0,
                        lines0,
                        cfg.root_pimc_steady_g4,
                        unspawned_0,
                        holes_s,
                    )
                {
                    done_sc[s] = Some(5_000_000);
                    continue;
                }
                let world_q = &world_qs[w][..need_q_len];
                let end_bag = world_end_bags[w];
                let in_hand0 = Self::hand_piece(held0, qc0, world_q);
                let avail0 = Self::avail_mask_from_q(held0, qc0, world_q, end_bag);
                let sc0 = (nds_cur as i64) * cfg.nds_pen
                    + Self::eval_state(&b0, rem0, in_hand0, avail0, cfg)
                    - cfg.no_g_credit * (ng_cur as i64);
                beams[s].push(BeamNode {
                    board: b0,
                    held: held0,
                    q_cursor: qc0 as u8,
                    rem_garbage: rem0,
                    nds_used: nds_cur,
                    no_g_moves: ng_cur,
                    first_idx: 0,
                    score: sc0,
                });
            }
        }

        let mut slot_counts: Vec<usize> = vec![0; n_slots];
        for step in 1..=horizon {
            self.resnet_pack.clear();
            for s in 0..n_slots {
                slot_counts[s] = 0;
                if done_sc[s].is_some() || beams[s].is_empty() {
                    continue;
                }
                let w = s % w_cnt;
                let world_q = &world_qs[w][..need_q_len];
                let world_bag = &world_bags[w][..need_q_len];
                let end_bag = world_end_bags[w];
                let w_holes: &[u16] = if nested_worlds {
                    &slot_holes[s]
                } else {
                    &world_holes[w]
                };
                let wq_len = world_q.len();

                self.pimc_next.clear();
                for i in 0..beams[s].len() {
                    let node = beams[s][i];
                    if node.rem_garbage == 0 {
                        continue;
                    }
                    let qc = node.q_cursor as usize;
                    let (c_nh, c_h) = if node.held.is_some() {
                        let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                        (c1, node.held)
                    } else {
                        let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                        let c2 = if qc + 1 < wq_len {
                            Some(world_q[qc + 1])
                        } else {
                            None
                        };
                        (c1, c2)
                    };

                    let t_pg = if prof { Some(Instant::now()) } else { None };
                    self.pgen
                        .generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);
                    if let Some(t0) = t_pg {
                        loc_pgen_ns += t0.elapsed().as_nanos() as u64;
                        loc_pgen_cnt += 1;
                    }

                    let t_ex = if prof { Some(Instant::now()) } else { None };
                    let ng = node
                        .no_g_moves
                        .saturating_add(u8::from(node.board.garbage_rows == 0 && node.rem_garbage > 0));
                    let ng_bonus = cfg.no_g_credit * (ng as i64);

                    for (fp_idx, &fp) in self.tmp_places.iter().enumerate() {
                        let branch_id: u8 = if nested_active {
                            if step == 1 {
                                fp_idx.min(254) as u8
                            } else {
                                (node.first_idx >> 8) as u8
                            }
                        } else {
                            0
                        };
                        let mut b2 = node.board;
                        let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                        let rem2 = node.rem_garbage.saturating_sub(ds as u16);
                        let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);

                        if rem2 == 0 && b2.rows < 20 {
                            let g_sc = -15_000_000 + ((step as i64) + 1) * 100 + (b2.rows as i64) * 5;
                            if g_sc < best_done[s] {
                                best_done[s] = g_sc;
                            }
                            if nested_active {
                                let e = best_done_m2[s].entry(branch_id).or_insert(i64::MAX);
                                if g_sc < *e {
                                    *e = g_sc;
                                }
                            }
                        }

                        if rem2 > 0 {
                            let spawn_ok = if cfg.root_pimc_opaque_after_d > 0
                                && step >= cfg.root_pimc_opaque_after_d
                            {
                                b2.spawn_fog_rows(rem2, lines)
                            } else {
                                Self::spawn_cheese_from_stream(
                                    &mut b2,
                                    rem2,
                                    lines,
                                    cfg.root_pimc_steady_g4,
                                    unspawned_0,
                                    w_holes,
                                )
                            };
                            if !spawn_ok {
                                continue;
                            }
                        }

                        let (new_held, next_qc) = if node.held.is_some() {
                            if fp.did_hold {
                                (c_nh, if c_nh.is_some() { qc + 1 } else { qc })
                            } else {
                                (node.held, qc + 1)
                            }
                        } else if fp.did_hold {
                            (c_nh, qc + 2)
                        } else {
                            (None, qc + 1)
                        };

                        let in_hand2 = Self::hand_piece(new_held, next_qc, world_q);
                        let avail2 = Self::avail_mask_from_q(new_held, next_qc, world_q, end_bag);
                        let raw_eval = sm_pre.evaluate_linear_board_with_bag_no_pe(&b2, rem2, in_hand2, avail2);
                        let sc = (nds_new as i64) * cfg.nds_pen + raw_eval - ng_bonus;
                        evals += 1;
                        if prof {
                            loc_pre_evals += 1;
                        }

                        let packed_idx = if nested_active {
                            ((lines & 0xF) as u16)
                                | (((ds & 0xF) as u16) << 4)
                                | ((branch_id as u16) << 8)
                        } else {
                            (lines as u16) | ((ds as u16) << 8)
                        };
                        self.pimc_next.push(BeamNode {
                            board: b2,
                            held: new_held,
                            q_cursor: next_qc as u8,
                            rem_garbage: rem2,
                            nds_used: nds_new,
                            no_g_moves: ng,
                            first_idx: packed_idx,
                            score: sc,
                        });
                    }
                    if let Some(t0) = t_ex {
                        loc_exp_ns += t0.elapsed().as_nanos() as u64;
                    }
                }

                let t_sd = if prof { Some(Instant::now()) } else { None };
                beams[s].clear();
                if self.pimc_next.is_empty() {
                    if let Some(t0) = t_sd {
                        loc_sort_ns += t0.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                self.pimc_next.sort_unstable_by_key(|n| n.score);
                self.pimc_seen.clear();
                if nested_active {
                    self.pimc_seen_nested.clear();
                    let mut loc_b_nodes = 0u64;
                    let mut loc_dup_boards = 0u64;
                    for i in 0..self.pimc_next.len() {
                        if beams[s].len() >= keep_lim {
                            break;
                        }
                        let ch = self.pimc_next[i];
                        let key = DedupKey {
                            board: ch.board,
                            held: ch.held,
                            rem_garbage: ch.rem_garbage,
                        };
                        let bid = (ch.first_idx >> 8) as u8;
                        if self.pimc_seen_nested.insert((key, bid)) {
                            if step >= 2 {
                                loc_b_nodes += 1;
                                if !self.pimc_seen.insert(key) {
                                    loc_dup_boards += 1;
                                }
                            }
                            beams[s].push(ch);
                        }
                    }
                    if loc_b_nodes > 0 {
                        NESTED_BEAM_NODES.fetch_add(loc_b_nodes, Ordering::Relaxed);
                        if loc_dup_boards > 0 {
                            NESTED_DUP_BOARD_NODES.fetch_add(loc_dup_boards, Ordering::Relaxed);
                        }
                    }
                } else {
                    for i in 0..self.pimc_next.len() {
                        if beams[s].len() >= keep_lim {
                            break;
                        }
                        let ch = self.pimc_next[i];
                        let key = DedupKey {
                            board: ch.board,
                            held: ch.held,
                            rem_garbage: ch.rem_garbage,
                        };
                        if self.pimc_seen.insert(key) {
                            beams[s].push(ch);
                        }
                    }
                }
                if let Some(t0) = t_sd {
                    loc_sort_ns += t0.elapsed().as_nanos() as u64;
                }
                let t_pk = if prof { Some(Instant::now()) } else { None };
                slot_counts[s] = beams[s].len();
                for ch in &beams[s] {
                    let ch_qc = ch.q_cursor as usize;
                    let mut next5 = [7u8; 5];
                    for k in 0..5 {
                        if ch_qc + k < wq_len {
                            next5[k] = world_q[ch_qc + k];
                        }
                    }
                    let bag_idx = if ch.held.is_some() {
                        ch_qc.saturating_sub(1)
                    } else {
                        ch_qc
                    };
                    let ch_bag = if bag_idx < world_bag.len() {
                        world_bag[bag_idx]
                    } else {
                        end_bag
                    };
                    let (ch_lines, ch_ds) = if cfg.resnet_no_trans {
                        (0u8, 0u8)
                    } else if nested_active {
                        ((ch.first_idx & 0xF) as u8, ((ch.first_idx >> 4) & 0xF) as u8)
                    } else {
                        ((ch.first_idx & 0xFF) as u8, (ch.first_idx >> 8) as u8)
                    };
                    Self::pack_resnet_rec(
                        &mut self.resnet_pack,
                        &ch.board,
                        ch.rem_garbage,
                        ch.held,
                        next5,
                        ch_bag,
                        ch_lines,
                        ch_ds,
                    );
                }
                if let Some(t0) = t_pk {
                    loc_pack_ns += t0.elapsed().as_nanos() as u64;
                }
            }

            if self.resnet_pack.is_empty() {
                break;
            }
            // Cross-world 44-byte deduplication (100% exact): send each unique board state to GPU once!
            let t_dd = if prof { Some(Instant::now()) } else { None };
            let n_total_rec = self.resnet_pack.len() / 44;
            self.resnet_dedup_map.clear();
            self.resnet_dedup_idx.clear();
            self.resnet_uniq_pack.clear();
            for chunk in self.resnet_pack.chunks_exact(44) {
                let mut key = [0u8; 44];
                key.copy_from_slice(chunk);
                if let Some(&uid) = self.resnet_dedup_map.get(&key) {
                    self.resnet_dedup_idx.push(uid);
                } else {
                    let uid = (self.resnet_uniq_pack.len() / 44) as u32;
                    self.resnet_dedup_map.insert(key, uid);
                    self.resnet_uniq_pack.extend_from_slice(chunk);
                    self.resnet_dedup_idx.push(uid);
                }
            }
            let n_uniq_rec = self.resnet_uniq_pack.len() / 44;
            if let Some(t0) = t_dd {
                loc_pack_ns += t0.elapsed().as_nanos() as u64;
                if step < 12 {
                    PROF_PLY_TOT[step].fetch_add(n_total_rec as u64, Ordering::Relaxed);
                    PROF_PLY_UNIQ[step].fetch_add(n_uniq_rec as u64, Ordering::Relaxed);
                }
            }
            // ONE single GPU forward pass for ALL unique boards across ALL roots × ALL worlds at this ply!
            let t_ipc = if prof { Some(Instant::now()) } else { None };
            let n_packed = n_uniq_rec as u64;
            std::mem::swap(&mut self.resnet_pack, &mut self.resnet_uniq_pack);
            let res_out = self.eval_resnet_packed(sock);
            std::mem::swap(&mut self.resnet_pack, &mut self.resnet_uniq_pack);
            if let Some(t0) = t_ipc {
                loc_ipc_ns += t0.elapsed().as_nanos() as u64;
                loc_ipc_calls += 1;
                loc_ipc_boards += n_packed;
            }
            let t_s2 = if prof { Some(Instant::now()) } else { None };
            let mut off = 0usize;
            for s in 0..n_slots {
                let cnt = slot_counts[s];
                if cnt == 0 {
                    continue;
                }
                let w = s % w_cnt;
                let world_q = &world_qs[w][..need_q_len];
                let end_bag = world_end_bags[w];
                for (i, ch) in beams[s].iter_mut().enumerate() {
                    let uid = self.resnet_dedup_idx[off + i] as usize;
                    let res_eval = (res_out[uid].1 * 100.0).round() as i64;
                    let combined = if cfg.resnet_is_residual {
                        let ch_qc = ch.q_cursor as usize;
                        let ch_hand = Self::hand_piece(ch.held, ch_qc, world_q);
                        let ch_avail = Self::avail_mask_from_q(ch.held, ch_qc, world_q, end_bag);
                        let bc4_eval = Self::eval_state(&ch.board, ch.rem_garbage, ch_hand, ch_avail, cfg);
                        bc4_eval + (cfg.resnet_blend_pct * res_eval) / 100
                    } else if blend_w >= 100 {
                        res_eval
                    } else {
                        let ch_qc = ch.q_cursor as usize;
                        let ch_hand = Self::hand_piece(ch.held, ch_qc, world_q);
                        let ch_avail = Self::avail_mask_from_q(ch.held, ch_qc, world_q, end_bag);
                        let bc4_eval = Self::eval_state(&ch.board, ch.rem_garbage, ch_hand, ch_avail, cfg);
                        ((100 - blend_w) * bc4_eval + blend_w * res_eval) / 100
                    };
                    ch.score = (ch.nds_used as i64) * cfg.nds_pen
                        + combined
                        - cfg.no_g_credit * (ch.no_g_moves as i64);
                    evals += 1;
                }
                off += cnt;
                beams[s].sort_unstable_by_key(|n| n.score);
                if !(nested_active && step == 1) {
                    beams[s].truncate(width);
                }
            }
            if nested_active && step == 1 {
                // Synchronize kept ply-2 branches across all `m_inner` worlds in each outer group
                // using conservative missing-branch imputation (worst_sc + 50), so all `m_inner`
                // inner worlds enter step 2 with the exact same `width` ply-2 moves.
                for ai in 0..eval_k {
                    for g in 0..nested_g {
                        let base = ai * w_cnt + g * m_inner;
                        let mut worst_sc = vec![5_000_000i64; m_inner];
                        let mut bid_scores: HashMap<u8, Vec<Option<i64>>, FxBuildHasher> =
                            HashMap::with_capacity_and_hasher(keep_lim, FxBuildHasher::default());
                        for u in 0..m_inner {
                            let s = base + u;
                            if let Some(last) = beams[s].last() {
                                worst_sc[u] = last.score.saturating_add(50);
                            }
                            for n in &beams[s] {
                                let bid = (n.first_idx >> 8) as u8;
                                let entry = bid_scores
                                    .entry(bid)
                                    .or_insert_with(|| vec![None; m_inner]);
                                if entry[u].map_or(true, |prev| n.score < prev) {
                                    entry[u] = Some(n.score);
                                }
                            }
                        }
                        let mut ranked_bids: Vec<(i64, u8)> = bid_scores
                            .iter()
                            .map(|(&bid, arr)| {
                                let mut sum: i64 = 0;
                                for u in 0..m_inner {
                                    sum = sum.saturating_add(arr[u].unwrap_or(worst_sc[u]));
                                }
                                (sum, bid)
                            })
                            .collect();
                        ranked_bids.sort_unstable_by_key(|&(sum, bid)| (sum, bid));
                        ranked_bids.truncate(width);
                        let keep_set: HashSet<u8, FxBuildHasher> =
                            ranked_bids.iter().map(|&(_, bid)| bid).collect();
                        for u in 0..m_inner {
                            let s = base + u;
                            beams[s].retain(|n| keep_set.contains(&((n.first_idx >> 8) as u8)));
                            beams[s].truncate(width);
                        }
                    }
                }
            }
            if let Some(t0) = t_s2 {
                loc_st2_ns += t0.elapsed().as_nanos() as u64;
            }
        }

        if let Some(t0) = t_lockstep_start {
            PROF_CALLS.fetch_add(1, Ordering::Relaxed);
            PROF_PGEN_NS.fetch_add(loc_pgen_ns, Ordering::Relaxed);
            PROF_PGEN_CNT.fetch_add(loc_pgen_cnt, Ordering::Relaxed);
            PROF_EXPAND_PRE_NS.fetch_add(loc_exp_ns, Ordering::Relaxed);
            PROF_PRE_EVALS.fetch_add(loc_pre_evals, Ordering::Relaxed);
            PROF_SORT_DEDUP_NS.fetch_add(loc_sort_ns, Ordering::Relaxed);
            PROF_PACK_NS.fetch_add(loc_pack_ns, Ordering::Relaxed);
            PROF_IPC_WAIT_NS.fetch_add(loc_ipc_ns, Ordering::Relaxed);
            PROF_IPC_CALLS.fetch_add(loc_ipc_calls, Ordering::Relaxed);
            PROF_IPC_BOARDS.fetch_add(loc_ipc_boards, Ordering::Relaxed);
            PROF_STAGE2_NS.fetch_add(loc_st2_ns, Ordering::Relaxed);
            PROF_TOTAL_LOCKSTEP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let mut out_scores = vec![5_000_000i64; n_slots];
        if nested_active {
            // Shared-m2 aggregation per (root, outer_group):
            // Every candidate `m2` branch_id is scored across ALL `m_inner` worlds;
            // if a branch was pruned in world `u`, apply conservative heuristic penalty
            // `missing_sc[u] = worst_beam_sc[u] + 50` to mitigate survivorship bias
            // (heuristic bound, not a mathematical zero-bias guarantee).
            for ai in 0..eval_k {
                for g in 0..nested_g {
                    let base = ai * w_cnt + g * m_inner;
                    let mut all_done = true;
                    for u in 0..m_inner {
                        if let Some(sc) = done_sc[base + u] {
                            out_scores[base + u] = sc;
                        } else {
                            all_done = false;
                        }
                    }
                    if all_done {
                        continue;
                    }
                    let mut missing_sc = vec![5_000_000i64; m_inner];
                    let mut bid_scores: HashMap<u8, Vec<Option<i64>>, FxBuildHasher> =
                        HashMap::with_capacity_and_hasher(width, FxBuildHasher::default());
                    for u in 0..m_inner {
                        let s = base + u;
                        if let Some(sc) = done_sc[s] {
                            missing_sc[u] = sc;
                            continue;
                        }
                        if let Some(last) = beams[s].last() {
                            missing_sc[u] = last.score.saturating_add(50);
                        }
                        for n in &beams[s] {
                            let bid = (n.first_idx >> 8) as u8;
                            let entry = bid_scores
                                .entry(bid)
                                .or_insert_with(|| vec![None; m_inner]);
                            if entry[u].map_or(true, |prev| n.score < prev) {
                                entry[u] = Some(n.score);
                            }
                        }
                        for (&bid, &g_sc) in &best_done_m2[s] {
                            let entry = bid_scores
                                .entry(bid)
                                .or_insert_with(|| vec![None; m_inner]);
                            if entry[u].map_or(true, |prev| g_sc < prev) {
                                entry[u] = Some(g_sc);
                            }
                        }
                    }
                    if bid_scores.is_empty() {
                        for u in 0..m_inner {
                            out_scores[base + u] = missing_sc[u];
                        }
                        continue;
                    }
                    let mut best_sum = i64::MAX;
                    let mut best_vec = vec![5_000_000i64; m_inner];
                    let mut best_imp = 0usize;
                    for arr in bid_scores.values() {
                        let mut sum: i64 = 0;
                        let mut cur = vec![0i64; m_inner];
                        let mut imp_u = 0usize;
                        for u in 0..m_inner {
                            let sc_u = if let Some(dsc) = done_sc[base + u] {
                                dsc
                            } else if let Some(v) = arr[u] {
                                v
                            } else {
                                imp_u += 1;
                                missing_sc[u]
                            };
                            cur[u] = sc_u;
                            sum = sum.saturating_add(sc_u);
                        }
                        if sum < best_sum {
                            best_sum = sum;
                            best_vec = cur;
                            best_imp = imp_u;
                        }
                    }
                    NESTED_GROUPS_TOTAL.fetch_add(1, Ordering::Relaxed);
                    NESTED_SURV_BIDS_SUM.fetch_add(bid_scores.len() as u64, Ordering::Relaxed);
                    NESTED_TOTAL_SLOTS.fetch_add(m_inner as u64, Ordering::Relaxed);
                    NESTED_IMPUTED_SLOTS.fetch_add(best_imp as u64, Ordering::Relaxed);
                    if best_imp == 0 {
                        NESTED_FULL_SURVIVE.fetch_add(1, Ordering::Relaxed);
                    }
                    for u in 0..m_inner {
                        out_scores[base + u] = best_vec[u];
                    }
                }
            }
        } else {
            for s in 0..n_slots {
                out_scores[s] = if let Some(sc) = done_sc[s] {
                    sc
                } else if best_done[s] != i64::MAX {
                    best_done[s]
                } else if beams[s].is_empty() {
                    5_000_000
                } else {
                    beams[s][0].score
                };
            }
        }
        (out_scores, evals)
    }

    fn root_pimc_eval_world(
        &mut self,
        root_board: &FastBoard,
        hold0: Option<u8>,
        cur0: Option<u8>,
        q_len: usize,
        rem_g0: u16,
        unspawned_0: usize,
        root_fp: FastPlace,
        second_fp: Option<FastPlace>,
        world_q: &[u8],
        world_bags: &[u8],
        end_bag: u8,
        world_holes: &[u16],
        horizon: usize,
        width: usize,
        allow_rollout: bool,
        w_seed: u64,
        cfg: &BeamConfig,
    ) -> (i64, usize) {
        if cfg.root_pimc_ds_target > 0 && second_fp.is_none() {
            return self.root_pimc_eval_world_ds(
                root_board,
                hold0,
                cur0,
                q_len,
                rem_g0,
                unspawned_0,
                root_fp,
                world_q,
                world_bags,
                end_bag,
                world_holes,
                horizon,
                width,
                allow_rollout,
                w_seed,
                cfg,
            );
        }
        let mut b0 = *root_board;
        let orient0 = &self.fst.shapes[root_fp.color_idx as usize].orients[root_fp.tf.2 as usize];
        let (lines0, ds0, _) = b0.place_and_sift(orient0, root_fp.norm_i, root_fp.norm_j);
        let rem0 = rem_g0.saturating_sub(ds0 as u16);
        if rem0 == 0 && b0.rows < 20 {
            return (-15_000_000 + 100 + (b0.rows as i64) * 5, 1);
        }
        if rem0 > 0
            && !Self::spawn_cheese_from_stream(
                &mut b0,
                rem0,
                lines0,
                cfg.root_pimc_steady_g4,
                unspawned_0,
                world_holes,
            )
        {
            return (5_000_000, 1);
        }

        let (mut held0, mut qc0) = if hold0.is_some() {
            if root_fp.did_hold {
                (cur0, if cur0.is_some() { 1 } else { 0 })
            } else {
                (hold0, 1.min(q_len))
            }
        } else if root_fp.did_hold {
            (cur0, 2.min(q_len))
        } else {
            (None, 1.min(q_len))
        };

        let mut rem_cur = rem0;
        let mut nds_cur = lines0.saturating_sub(ds0) as u16;
        let mut ng_cur = u8::from(root_board.garbage_rows == 0 && rem_g0 > 0);
        let mut start_step = 1usize;

        if let Some(fp2) = second_fp {
            let shape2 = &self.fst.shapes[fp2.color_idx as usize];
            let r2 = fp2.tf.2 as usize;
            if shape2.intersects(&b0, fp2.tf.0, fp2.tf.1, r2)
                || !shape2.intersects(&b0, fp2.tf.0 - 1, fp2.tf.1, r2)
            {
                return (5_000_000, 1);
            }
            let orient2 = &shape2.orients[r2];
            let ng_add = u8::from(b0.garbage_rows == 0 && rem_cur > 0);
            let (lines2, ds2, _) = b0.place_and_sift(orient2, fp2.norm_i, fp2.norm_j);
            rem_cur = rem_cur.saturating_sub(ds2 as u16);
            nds_cur = nds_cur.saturating_add(lines2.saturating_sub(ds2) as u16);
            ng_cur = ng_cur.saturating_add(ng_add);
            if rem_cur == 0 && b0.rows < 20 {
                return (-15_000_000 + 200 + (b0.rows as i64) * 5, 1);
            }
            if rem_cur > 0
                && !Self::spawn_cheese_from_stream(
                    &mut b0,
                    rem_cur,
                    lines2,
                    cfg.root_pimc_steady_g4,
                    unspawned_0,
                    world_holes,
                )
            {
                return (5_000_000, 1);
            }
            let wq_len_cur = world_q.len();
            let c_nh2 = if qc0 < wq_len_cur { Some(world_q[qc0]) } else { None };
            let (nh2, nqc2) = if held0.is_some() {
                if fp2.did_hold {
                    (c_nh2, if c_nh2.is_some() { qc0 + 1 } else { qc0 })
                } else {
                    (held0, qc0 + 1)
                }
            } else if fp2.did_hold {
                (c_nh2, qc0 + 2)
            } else {
                (None, qc0 + 1)
            };
            held0 = nh2;
            qc0 = nqc2.min(wq_len_cur);
            start_step = 2;
        }

        let in_hand0 = Self::hand_piece(held0, qc0, world_q);
        let avail0 = Self::avail_mask_from_q(held0, qc0, world_q, end_bag);
        let sc0 = (nds_cur as i64) * cfg.nds_pen
            + Self::eval_state(&b0, rem_cur, in_hand0, avail0, cfg)
            - cfg.no_g_credit * (ng_cur as i64);

        self.pimc_beam.clear();
        self.pimc_beam.push(BeamNode {
            board: b0,
            held: held0,
            q_cursor: qc0 as u8,
            rem_garbage: rem_cur,
            nds_used: nds_cur,
            no_g_moves: ng_cur,
            first_idx: 0,
            score: sc0,
        });

        let mut best_done = i64::MAX;
        let mut evals = 1usize;
        let width = width.max(4);
        let wq_len = world_q.len();

        for step in start_step..=horizon {
            if self.pimc_beam.is_empty() {
                break;
            }
            self.pimc_next.clear();

            for i in 0..self.pimc_beam.len() {
                let node = self.pimc_beam[i];
                if node.rem_garbage == 0 {
                    continue;
                }
                let qc = node.q_cursor as usize;
                let (c_nh, c_h) = if node.held.is_some() {
                    let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                    (c1, node.held)
                } else {
                    let c1 = if qc < wq_len { Some(world_q[qc]) } else { None };
                    let c2 = if qc + 1 < wq_len {
                        Some(world_q[qc + 1])
                    } else {
                        None
                    };
                    (c1, c2)
                };

                self.pgen
                    .generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);

                let ng = node
                    .no_g_moves
                    .saturating_add(u8::from(node.board.garbage_rows == 0 && node.rem_garbage > 0));
                let ng_bonus = cfg.no_g_credit * (ng as i64);

                for &fp in &self.tmp_places {
                    let mut b2 = node.board;
                    let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                    let rem2 = node.rem_garbage.saturating_sub(ds as u16);
                    let nds_new = node.nds_used.saturating_add(lines.saturating_sub(ds) as u16);

                    if rem2 == 0 && b2.rows < 20 {
                        let g_sc = -15_000_000 + ((step as i64) + 1) * 100 + (b2.rows as i64) * 5;
                        if g_sc < best_done {
                            best_done = g_sc;
                        }
                    }

                    if rem2 > 0 {
                        let spawn_ok = if cfg.root_pimc_opaque_after_d > 0
                            && step >= cfg.root_pimc_opaque_after_d
                        {
                            b2.spawn_fog_rows(rem2, lines)
                        } else {
                            Self::spawn_cheese_from_stream(
                                &mut b2,
                                rem2,
                                lines,
                                cfg.root_pimc_steady_g4,
                                unspawned_0,
                                world_holes,
                            )
                        };
                        if !spawn_ok {
                            continue;
                        }
                    }

                    let (new_held, next_qc) = if node.held.is_some() {
                        if fp.did_hold {
                            (c_nh, if c_nh.is_some() { qc + 1 } else { qc })
                        } else {
                            (node.held, qc + 1)
                        }
                    } else if fp.did_hold {
                        (c_nh, qc + 2)
                    } else {
                        (None, qc + 1)
                    };

                    let in_hand2 = Self::hand_piece(new_held, next_qc, world_q);
                    let avail2 = Self::avail_mask_from_q(new_held, next_qc, world_q, end_bag);
                    let use_2stage = cfg.root_pimc_mlp_rerank_k > 0 && cfg.spatial_model.is_some();
                    let raw_eval = if use_2stage {
                        let sm = cfg.spatial_model.as_ref().unwrap();
                        sm.evaluate_linear_board_with_bag_no_pe(&b2, rem2, in_hand2, avail2)
                    } else {
                        Self::eval_state(&b2, rem2, in_hand2, avail2, cfg)
                    };
                    let sc = (nds_new as i64) * cfg.nds_pen + raw_eval - ng_bonus;
                    evals += 1;

                    self.pimc_next.push(BeamNode {
                        board: b2,
                        held: new_held,
                        q_cursor: next_qc as u8,
                        rem_garbage: rem2,
                        nds_used: nds_new,
                        no_g_moves: ng,
                        first_idx: (lines as u16) | ((ds as u16) << 8),
                        score: sc,
                    });
                }
            }

            if self.pimc_next.is_empty() {
                self.pimc_beam.clear();
                break;
            }
            self.pimc_next.sort_unstable_by_key(|n| n.score);
            self.pimc_beam.clear();
            self.pimc_seen.clear();
            let use_2stage = cfg.root_pimc_mlp_rerank_k > 0 && cfg.spatial_model.is_some();
            let keep_lim = if use_2stage {
                cfg.root_pimc_mlp_rerank_k.max(width)
            } else {
                width
            };
            for i in 0..self.pimc_next.len() {
                if self.pimc_beam.len() >= keep_lim {
                    break;
                }
                let ch = self.pimc_next[i];
                let key = DedupKey {
                    board: ch.board,
                    held: ch.held,
                    rem_garbage: ch.rem_garbage,
                };
                if self.pimc_seen.insert(key) {
                    self.pimc_beam.push(ch);
                }
            }
            if use_2stage {
                if cfg.resnet_blend_pct > 0 && cfg.resnet_sock.is_some() {
                    let sock = cfg.resnet_sock.as_deref().unwrap();
                    self.resnet_pack.clear();
                    for ch in &self.pimc_beam {
                        let ch_qc = ch.q_cursor as usize;
                        let mut next5 = [7u8; 5];
                        for k in 0..5 {
                            if ch_qc + k < wq_len {
                                next5[k] = world_q[ch_qc + k];
                            }
                        }
                        let bag_idx = if ch.held.is_some() {
                            ch_qc.saturating_sub(1)
                        } else {
                            ch_qc
                        };
                        let ch_bag = if bag_idx < world_bags.len() {
                            world_bags[bag_idx]
                        } else {
                            end_bag
                        };
                        let (ch_lines, ch_ds) = if cfg.resnet_no_trans {
                            (0u8, 0u8)
                        } else {
                            ((ch.first_idx & 0xFF) as u8, (ch.first_idx >> 8) as u8)
                        };
                        Self::pack_resnet_rec(
                            &mut self.resnet_pack,
                            &ch.board,
                            ch.rem_garbage,
                            ch.held,
                            next5,
                            ch_bag,
                            ch_lines,
                            ch_ds,
                        );
                    }
                    let res_out = self.eval_resnet_packed(sock);
                    let w = cfg.resnet_blend_pct.clamp(0, 100);
                    for (idx, ch) in self.pimc_beam.iter_mut().enumerate() {
                        let res_eval = (res_out[idx].1 * 100.0).round() as i64;
                        let combined = if cfg.resnet_is_residual {
                            let ch_qc = ch.q_cursor as usize;
                            let ch_hand = Self::hand_piece(ch.held, ch_qc, world_q);
                            let ch_avail = Self::avail_mask_from_q(ch.held, ch_qc, world_q, end_bag);
                            let bc4_eval = Self::eval_state(&ch.board, ch.rem_garbage, ch_hand, ch_avail, cfg);
                            bc4_eval + (cfg.resnet_blend_pct * res_eval) / 100
                        } else if w >= 100 {
                            res_eval
                        } else {
                            let ch_qc = ch.q_cursor as usize;
                            let ch_hand = Self::hand_piece(ch.held, ch_qc, world_q);
                            let ch_avail = Self::avail_mask_from_q(ch.held, ch_qc, world_q, end_bag);
                            let bc4_eval = Self::eval_state(&ch.board, ch.rem_garbage, ch_hand, ch_avail, cfg);
                            ((100 - w) * bc4_eval + w * res_eval) / 100
                        };
                        ch.score = (ch.nds_used as i64) * cfg.nds_pen
                            + combined
                            - cfg.no_g_credit * (ch.no_g_moves as i64);
                        evals += 1;
                    }
                } else {
                    for ch in &mut self.pimc_beam {
                        let ch_qc = ch.q_cursor as usize;
                        let ch_hand = Self::hand_piece(ch.held, ch_qc, world_q);
                        let ch_avail = Self::avail_mask_from_q(ch.held, ch_qc, world_q, end_bag);
                        ch.score = (ch.nds_used as i64) * cfg.nds_pen
                            + Self::eval_state(&ch.board, ch.rem_garbage, ch_hand, ch_avail, cfg)
                            - cfg.no_g_credit * (ch.no_g_moves as i64);
                        evals += 1;
                    }
                }
                self.pimc_beam.sort_unstable_by_key(|n| n.score);
                self.pimc_beam.truncate(width);
            }
        }

        if best_done != i64::MAX {
            return (best_done, evals);
        }
        if self.pimc_beam.is_empty() {
            return (5_000_000, evals);
        }

        if allow_rollout && cfg.root_pimc_nc_steps > 0 {
            let check_k = self.pimc_beam.len().min(2);
            let nc_steps = cfg.root_pimc_nc_steps.min(24);
            let wq_len = world_q.len();
            let mut best_nc = i64::MAX;
            for li in 0..check_k {
                let leaf = self.pimc_beam[li];
                let mut b = leaf.board;
                let mut held = leaf.held;
                let mut qc = leaf.q_cursor as usize;
                let mut rem = leaf.rem_garbage;
                let mut nds = leaf.nds_used;
                let mut ng = leaf.no_g_moves;
                let mut steps_done = 0usize;
                let mut won_sc: Option<i64> = None;
                let mut topped = false;

                for _ in 0..nc_steps {
                    if rem == 0 {
                        won_sc = Some(-15_000_000 + ((horizon + 1 + steps_done) as i64) * 100 + (b.rows as i64) * 5);
                        break;
                    }
                    let (c_nh, c_h) = if held.is_some() {
                        (if qc < wq_len { Some(world_q[qc]) } else { None }, held)
                    } else {
                        (
                            if qc < wq_len { Some(world_q[qc]) } else { None },
                            if qc + 1 < wq_len { Some(world_q[qc + 1]) } else { None },
                        )
                    };
                    if c_nh.is_none() && c_h.is_none() {
                        break;
                    }
                    self.pgen
                        .generate_for_state(&self.fst, &b, c_nh, c_h, &mut self.tmp_places);
                    if self.tmp_places.is_empty() {
                        topped = true;
                        break;
                    }

                    let mut best_step_sc = i64::MAX;
                    let mut best_next: Option<(FastBoard, Option<u8>, usize, u16, u16, u8)> = None;
                    let ng_next = ng.saturating_add(u8::from(b.garbage_rows == 0 && rem > 0));
                    let ng_bonus = cfg.no_g_credit * (ng_next as i64);

                    for &fp in &self.tmp_places {
                        let mut b2 = b;
                        let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                        let (lines, ds, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                        let rem2 = rem.saturating_sub(ds as u16);
                        let nds2 = nds.saturating_add(lines.saturating_sub(ds) as u16);
                        if rem2 == 0 && b2.rows < 20 {
                            let wsc = -15_000_000 + ((horizon + 2 + steps_done) as i64) * 100 + (b2.rows as i64) * 5;
                            if wsc < best_step_sc {
                                best_step_sc = wsc;
                                best_next = Some((b2, held, qc, 0, nds2, ng_next));
                            }
                            continue;
                        }
                        if !Self::spawn_cheese_from_stream(
                            &mut b2,
                            rem2,
                            lines,
                            cfg.root_pimc_steady_g4,
                            unspawned_0,
                            world_holes,
                        ) {
                            continue;
                        }
                        let (new_held, next_qc) = if held.is_some() {
                            if fp.did_hold {
                                (c_nh, if c_nh.is_some() { (qc + 1).min(wq_len) } else { qc })
                            } else {
                                (held, (qc + 1).min(wq_len))
                            }
                        } else if fp.did_hold {
                            (c_nh, (qc + 2).min(wq_len))
                        } else {
                            (None, (qc + 1).min(wq_len))
                        };
                        let in_h2 = Self::hand_piece(new_held, next_qc, world_q);
                        // Non-clairvoyant: only observe current hand + next 5 pieces window (not full world_q)
                        let win_end = (next_qc + 5).min(wq_len);
                        let av2 = Self::avail_mask_from_q(new_held, next_qc, &world_q[..win_end], end_bag);
                        let sc = (nds2 as i64) * cfg.nds_pen
                            + Self::eval_state(&b2, rem2, in_h2, av2, cfg)
                            - ng_bonus;
                        evals += 1;
                        if sc < best_step_sc {
                            best_step_sc = sc;
                            best_next = Some((b2, new_held, next_qc, rem2, nds2, ng_next));
                        }
                    }

                    if let Some((nb, nh, nqc, nrem, nnds, nng)) = best_next {
                        b = nb;
                        held = nh;
                        qc = nqc;
                        rem = nrem;
                        nds = nnds;
                        ng = nng;
                        steps_done += 1;
                        if rem == 0 {
                            won_sc = Some(-15_000_000 + ((horizon + 1 + steps_done) as i64) * 100 + (b.rows as i64) * 5);
                            break;
                        }
                    } else {
                        topped = true;
                        break;
                    }
                }

                let l_sc = if let Some(wsc) = won_sc {
                    wsc
                } else if topped {
                    5_000_000 - (steps_done as i64) * 1000
                } else {
                    let hc = Self::hand_piece(held, qc, world_q);
                    let win_end = (qc + 5).min(wq_len);
                    let av = Self::avail_mask_from_q(held, qc, &world_q[..win_end], end_bag);
                    evals += 1;
                    (steps_done as i64) * 100
                        + (nds as i64) * cfg.nds_pen
                        + Self::eval_leaf_state(&b, rem, hc, av, cfg)
                        - cfg.no_g_credit * (ng as i64)
                };
                if l_sc < best_nc {
                    best_nc = l_sc;
                }
            }
            return (best_nc, evals);
        }

        if allow_rollout && cfg.rollout_top_k > 0 {
            let check_k = self.pimc_beam.len().min(2);
            let mut best_roll = i64::MAX;
            for li in 0..check_k {
                let leaf = self.pimc_beam[li];
                let hc = Self::hand_piece(leaf.held, leaf.q_cursor as usize, world_q);
                let l_sc = if let Some(in_h) = hc {
                    let bag_idx = if leaf.held.is_some() {
                        (leaf.q_cursor as usize).saturating_sub(1)
                    } else {
                        leaf.q_cursor as usize
                    };
                    let l_bag = if bag_idx < world_bags.len() {
                        world_bags[bag_idx]
                    } else {
                        end_bag
                    };
                    let (r_sc, r_ev) = self.rollout_7bag(
                        leaf.board,
                        in_h,
                        leaf.rem_garbage,
                        leaf.no_g_moves,
                        l_bag,
                        w_seed,
                        0,
                        cfg,
                    );
                    evals += r_ev;
                    (leaf.nds_used as i64) * cfg.nds_pen + r_sc
                } else {
                    leaf.score
                };
                if l_sc < best_roll {
                    best_roll = l_sc;
                }
            }
            (best_roll, evals)
        } else if allow_rollout && cfg.spatial_rerank_only && cfg.spatial_model.is_some() {
            let check_k = self.pimc_beam.len().min(10);
            let mut best_leaf = i64::MAX;
            for li in 0..check_k {
                let leaf = self.pimc_beam[li];
                let hc = Self::hand_piece(leaf.held, leaf.q_cursor as usize, world_q);
                let av = Self::avail_mask_from_q(leaf.held, leaf.q_cursor as usize, world_q, end_bag);
                evals += 1;
                let sc = (leaf.nds_used as i64) * cfg.nds_pen
                    + Self::eval_leaf_state(&leaf.board, leaf.rem_garbage, hc, av, cfg)
                    - cfg.no_g_credit * (leaf.no_g_moves as i64);
                if sc < best_leaf {
                    best_leaf = sc;
                }
            }
            (best_leaf, evals)
        } else {
            (self.pimc_beam[0].score, evals)
        }
    }

    pub fn inputs_for_place(
        &mut self,
        shtb: &ShapeTable,
        matrix: &BasicMatrix,
        fp: FastPlace,
    ) -> Option<Vec<Input>> {
        self.build_inputs(shtb, matrix, fp)
    }

    fn build_inputs(
        &mut self,
        shtb: &ShapeTable,
        matrix: &BasicMatrix,
        fp: FastPlace,
    ) -> Option<Vec<Input>> {
        let color = idx_to_color(fp.color_idx as usize);
        let sr = shtb.shape(color)?;
        let norm = sr.normalize(fp.tf);
        let path = self.ffind.find(matrix, sr, norm).ok()?;
        let mut inputs = Vec::with_capacity(path.len() + 2);
        if fp.did_hold {
            inputs.push(Input::Hold);
        }
        inputs.extend(path);
        inputs.push(Input::HD);
        Some(inputs)
    }
}

#[cfg(all(test, feature = "block-stacker"))]
mod test {
    use super::*;
    use crate::{shape::srs, StackerExt};
    use block_stacker::{Config as BSConfig, Ruleset, Stacker};

    #[test]
    fn test_bag_tracker_matches_7bag_invariants() {
        let mut cfg = BSConfig::default();
        cfg.prng_seed = Some(42);
        cfg.garbage.total_lines = Some(100);
        let mut stacker = Stacker::new(Ruleset::guideline().into(), cfg);
        let mut tracker = BagTracker::new();

        for step in 0..70 {
            let snap = match stacker.snapshot() {
                Some(s) => s,
                None => break,
            };
            let mask = tracker.observe(snap.hold, &snap.queue);
            if step == 0 {
                assert_eq!(mask.count_ones(), 1);
            }
            assert!(mask != 0 && mask <= 0x7F);
            if step % 3 == 0 && stacker.held().is_none() {
                stacker.hold();
            }
            let dir = (step % 7) as i16 - 3;
            for _ in 0..dir.abs() {
                stacker.move_horizontal(if dir > 0 { 1 } else { -1 });
            }
            stacker.hard_drop();
        }
    }

    #[test]
    fn test_beam_search_outputs_valid_inputs() {
        let shtb = srs();
        let mut searcher = BeamSearcher::new(&shtb);
        let mut cfg = BSConfig::default();
        cfg.prng_seed = Some(1);
        cfg.garbage.total_lines = Some(100);
        let mut stacker = Stacker::new(Ruleset::guideline().into(), cfg);
        let mut tracker = BagTracker::new();
        let bcfg = BeamConfig::default();

        for _ in 0..15 {
            let snap = stacker.snapshot().unwrap();
            let garbage_rows = {
                let mut max_g = 0u16;
                let mut any_g = false;
                for ((r, _), cc) in stacker.matrix() {
                    if cc == 'G' {
                        any_g = true;
                        max_g = max_g.max(r + 1);
                    }
                }
                if any_g { max_g } else { 0 }
            };
            let mask = tracker.observe(snap.hold, &snap.queue);
            let ctx = GameContext {
                garbage_rows: Some(garbage_rows),
                remaining_garbage: Some(100),
                next_bag_mask: Some(mask),
            };
            let res = searcher.search(&shtb, &snap, ctx, &bcfg).expect("beam move");
            let mut inputs = res.inputs;
            assert_eq!(inputs.pop(), Some(Input::HD));
            stacker.run(inputs);
            stacker.hard_drop();
        }
    }

    #[test]
    fn test_fog_spawn_bag_det_and_endgame_solver() {
        use crate::ai::fast::OPAQUE_GARBAGE_ROW;
        // Verify FastBoard fog spawn & materialization invariants
        let mut fb = FastBoard::empty();
        assert!(!fb.has_opaque_top_garbage());
        assert!(fb.spawn_fog_rows(20, 0));
        assert_eq!(fb.garbage_rows, 9);
        assert_eq!(fb.rows, 9);
        assert!(fb.has_opaque_top_garbage());
        for r in 0..9 {
            assert_eq!(fb.data[r], OPAQUE_GARBAGE_ROW);
        }
        let mut rng = 12345u64;
        fb.materialize_fog_holes(&mut rng);
        assert!(!fb.has_opaque_top_garbage());
        for r in 0..9 {
            let h = (!fb.data[r] & 0x3FF).trailing_zeros();
            assert!(h < 10);
            assert_eq!((fb.data[r] & 0x3FF).count_ones(), 9);
            if r > 0 {
                let h_below = (!fb.data[r - 1] & 0x3FF).trailing_zeros();
                assert_ne!(h, h_below);
            }
        }

        // Verify BeamSearcher with bag_det_extend + fog_spawn + endgame_solver
        let shtb = srs();
        let mut searcher = BeamSearcher::new(&shtb);
        let mut cfg = BSConfig::default();
        cfg.prng_seed = Some(7);
        cfg.garbage.total_lines = Some(10);
        let mut stacker = Stacker::new(Ruleset::guideline().into(), cfg);
        let mut tracker = BagTracker::new();
        let mut bcfg = BeamConfig::default();
        bcfg.beam_width = 120;
        bcfg.max_per_root = 24;
        bcfg.bag_det_extend = true;
        bcfg.fog_spawn = true;
        bcfg.endgame_solver = true;
        bcfg.rollout_per_root = 2;

        let mut ds_total = 0usize;
        for _ in 0..40 {
            if ds_total >= 10 {
                break;
            }
            let snap = stacker.snapshot().unwrap();
            let g_rows = {
                let mut max_g = 0u16;
                let mut any_g = false;
                for ((r, _), cc) in stacker.matrix() {
                    if cc == 'G' {
                        any_g = true;
                        max_g = max_g.max(r + 1);
                    }
                }
                if any_g { max_g } else { 0 }
            };
            let rem_g = 10usize.saturating_sub(ds_total) as u16;
            let mask = tracker.observe(snap.hold, &snap.queue);
            let ctx = GameContext {
                garbage_rows: Some(g_rows),
                remaining_garbage: Some(rem_g),
                next_bag_mask: Some(mask),
            };
            let res = searcher.search(&shtb, &snap, ctx, &bcfg).expect("beam move");
            let mut inputs = res.inputs;
            assert_eq!(inputs.pop(), Some(Input::HD));
            stacker.run(inputs);
            let (_, ds) = stacker.hard_drop();
            ds_total += ds;
        }
        assert_eq!(ds_total, 10);
    }

    #[test]
    fn test_eval_core_ex_ensemble2_uses_both_models() {
        use crate::ai::spatial_val::SpatialValueModel;
        use std::sync::Arc;

        let mut fb = FastBoard::empty();
        fb.data[0] = 0xFC00 | (0x3FF & !(1u16 << 4));
        fb.rows = 1;
        fb.garbage_rows = 1;

        let mut m1 = SpatialValueModel::default();
        m1.lin_bias = 10.0;
        m1.b3 = 1.0;
        m1.prepare_fast();

        let mut m2 = SpatialValueModel::default();
        m2.lin_bias = 20.0;
        m2.b3 = 3.0;
        m2.prepare_fast();

        let m1_arc = Arc::new(m1);
        let m2_arc = Arc::new(m2);

        let mut cfg1 = BeamConfig::default();
        cfg1.spatial_model = Some(m1_arc.clone());
        let s1 = BeamSearcher::eval_core_ex(&fb, 10, Some(0), 0x7F, &cfg1, true);

        let mut cfg2 = BeamConfig::default();
        cfg2.spatial_model = Some(m2_arc.clone());
        let s2 = BeamSearcher::eval_core_ex(&fb, 10, Some(0), 0x7F, &cfg2, true);

        let mut cfg_ens = BeamConfig::default();
        cfg_ens.spatial_model = Some(m1_arc.clone());
        cfg_ens.spatial_model_2 = Some(m2_arc.clone());
        let s_ens = BeamSearcher::eval_core_ex(&fb, 10, Some(0), 0x7F, &cfg_ens, true);

        let expected = m1_arc.evaluate_board_with_bag_ensemble2(&m2_arc, &fb, 10, Some(0), 0x7F, true);
        assert_ne!(s1, s2);
        assert_ne!(s_ens, s1);
        assert_ne!(s_ens, s2);
        assert_eq!(s_ens, expected);
    }
}
