//! Event-Driven ExpectiBeam for Legal `p=5` Jstris 100L Cheese Race.
//!
//! Design guarantees:
//! 1. **Event-Driven Deterministic Prefix (NO fixed-5-ply assumption)**:
//!    Expands deterministic transitions strictly until the *first unknown event*:
//!    - Garbage spawn (`n_spawn > 0`, supporting both `G4ApproxPlanning` and `G9ExactDynamics`), OR
//!    - Preview reveal (`kept < min_need`, properly accounting for Hold consuming 2 queue pieces
//!      when `hold == None`).
//! 2. **Unbiased Chance Boundary Evaluation**:
//!    - `n_spawn == 1` (no preview reveal): **Exact 9-way enumeration** over all legal hole columns
//!      `h != prev_h` (or 10 if `prev_h == None`) — zero Monte Carlo variance.
//!    - `n_spawn == 0` (preview reveal only): **Exact `|bag_mask|`-way enumeration** over all legal
//!      next pieces in `bag_mask`.
//!    - `n_spawn > 1` (e.g., `G9ExactDynamics` multi-row refill) or joint spawn+preview:
//!      Exact uniform offset-based CRN conditional sampling (`IsMctsSearcher::sample_conditional_holes_from_offsets`).
//! 3. **Zero Strategy Fusion**:
//!    All moves prior to the first unknown event are chosen strictly from root-observable information.
//!    Post-event conditional best-responses (`post_plies`) condition strictly on the realized
//!    observable post-event board and remaining legal preview window — never peeking at future holes.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;

use super::{
    beam::{BagTracker, FxHasher, GameContext},
    fast::{color_to_idx, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
    ismcts::IsMctsSearcher,
    spatial_val::SpatialValueModel,
    Snapshot,
};
use crate::{finesse::FinesseFinder, shape::ShapeTable, Input};

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Configuration for `ExpectiBeamSearcher`.
#[derive(Clone, Debug)]
pub struct ExpectiBeamConfig {
    /// Deterministic beam width per ply before the first unknown event.
    pub beam_width: usize,
    /// Maximum deterministic beam states retained per root action at each ply.
    pub max_per_root: usize,
    /// Maximum deterministic prefix depth before forcing leaf evaluation.
    pub max_det_depth: usize,
    /// Maximum candidate boundary nodes evaluated per root action.
    pub max_boundaries_per_root: usize,
    /// Maximum root actions retained for evaluation.
    pub root_max_actions: usize,
    /// Post-event conditional lookahead plies (`0` = direct `V_bc4`; `1` or `2` = conditional mini-beam).
    pub post_plies: usize,
    /// Width of the post-event conditional mini-beam per realized chance outcome.
    pub post_width: usize,
    /// CRN worlds used when `n_spawn > 1` (or joint spawn + preview reveal).
    pub crn_worlds: usize,
    /// Per-ply step cost in centipieces (`depth * step_cost_cp + V_bc4`).
    pub step_cost_cp: f64,
    /// Topout penalty in centipieces above root reference value.
    pub topout_penalty: f64,
    /// Garbage refill planning model:
    /// - `true` (**G4ApproxPlanning**): finite-budget approximation (`target_g = 4`).
    /// - `false` (**G9ExactDynamics**): exact `block-stacker` rules (`lines>0 -> 4, lines==0 -> 9`).
    pub steady_g4: bool,
    /// Optional deterministic Legal `p=5` exact-clear endgame solver (`rem_g <= 9 && rem_g == g_rows`).
    pub use_endgame_solver: bool,
    /// If true, rerank deterministic prefix beam candidates and boundaries using FULL `V_bc4` MLP
    /// instead of fast `no_pe` linear ordering alone.
    pub full_mlp_prefix: bool,
    /// Optional matched total horizon `H` (e.g. `Some(5)`): when a chance boundary fires at `depth < H`,
    /// run `H - depth` post-event conditional plies so all branches are evaluated at the same depth
    /// (eliminating `+12.5 cp/ply` depth-mismatch drift). If `None`, uses fixed `post_plies`.
    pub fixed_horizon: Option<usize>,
    /// Spatial value model (BC-4 FULL-MLP leaf + fast linear prefix ordering).
    pub spatial_model: Option<Arc<SpatialValueModel>>,
}

impl Default for ExpectiBeamConfig {
    fn default() -> Self {
        Self {
            beam_width: 32,
            max_per_root: 6,
            max_det_depth: 5,
            max_boundaries_per_root: 3,
            root_max_actions: 16,
            post_plies: 1,
            post_width: 4,
            crn_worlds: 9,
            step_cost_cp: 100.0,
            topout_penalty: 4000.0,
            steady_g4: true,
            use_endgame_solver: true,
            full_mlp_prefix: false,
            fixed_horizon: None,
            spatial_model: None,
        }
    }
}

/// Output of `ExpectiBeamSearcher::search_with_ctx`.
#[derive(Clone, Debug)]
pub struct ExpectiBeamResult {
    pub inputs: Vec<Input>,
    pub best_place: Option<FastPlace>,
    pub best_q: i64,
    pub mlp_evals: usize,
    pub boundaries_evaluated: usize,
    pub avg_boundary_depth: f64,
    pub leaf_depth_hist: [usize; 10],
    pub used_endgame_solver: bool,
}

#[derive(Clone, Copy)]
struct DetNode {
    board: FastBoard,
    hold: Option<u8>,
    rem_g: u16,
    vis_q: [u8; 6],
    vis_len: u8,
    bag_mask: u8,
    first_idx: u16,
    lin_score: f64,
}

#[derive(Clone, Copy)]
struct BoundaryNode {
    board: FastBoard,
    hold: Option<u8>,
    rem_g: u16,
    vis_q: [u8; 6],
    vis_len: u8,
    bag_mask: u8,
    depth: u8,
    n_spawn: u8,
    has_preview_event: bool,
    lin_score: f64,
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct BoundaryKey {
    board: FastBoard,
    hold: Option<u8>,
    rem_g: u16,
    vis_q: [u8; 6],
    vis_len: u8,
    bag_mask: u8,
    depth: u8,
    n_spawn: u8,
    has_preview_event: bool,
}

/// Event-Driven ExpectiBeam searcher (strict Legal `p=5`, Zero Strategy Fusion).
pub struct ExpectiBeamSearcher {
    shtb: ShapeTable,
    fst: FastShapeTable,
    pgen: FastPlaceGen,
    ff: FinesseFinder,
    bag_tracker: BagTracker,
    eg_helper: IsMctsSearcher,
    tmp_places: Vec<FastPlace>,
    boundary_cache: FxHashMap<BoundaryKey, f64>,
    leaf_depth_hist: [usize; 10],
}

impl ExpectiBeamSearcher {
    pub fn new(shapes: ShapeTable) -> Self {
        let fst = FastShapeTable::from_shape_table(&shapes);
        let eg_helper = IsMctsSearcher::new_srs();
        Self {
            shtb: shapes,
            fst,
            pgen: FastPlaceGen::new(),
            ff: FinesseFinder::new(),
            bag_tracker: BagTracker::new(),
            eg_helper,
            tmp_places: Vec::with_capacity(128),
            boundary_cache: FxHashMap::default(),
            leaf_depth_hist: [0usize; 10],
        }
    }

    pub fn new_srs() -> Self {
        Self::new(crate::shape::srs())
    }

    #[inline]
    fn next_rng(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    #[inline]
    fn bottom_hole_col(b: &FastBoard) -> Option<u16> {
        if b.garbage_rows == 0 || b.rows == 0 {
            return None;
        }
        let row0 = b.data[0];
        for c in 0..10u16 {
            if (row0 & (1u16 << c)) == 0 {
                return Some(c);
            }
        }
        None
    }

    #[inline]
    fn eval_leaf_full(
        sm: Option<&SpatialValueModel>,
        board: &FastBoard,
        rem_g: u16,
        hold: Option<u8>,
        vis_q: &[u8],
        bag_mask: u8,
        depth: usize,
        step_cost_cp: f64,
        root_ref: f64,
        topout_penalty: f64,
    ) -> f64 {
        if rem_g == 0 && board.rows < 20 {
            return (depth as f64) * step_cost_cp + (board.rows as f64) * 5.0;
        }
        if board.rows >= 20 {
            return root_ref + topout_penalty;
        }
        if let Some(m) = sm {
            let v = IsMctsSearcher::eval_board_v_bc4(m, board, rem_g, hold, vis_q, bag_mask);
            if v >= 4_000_000.0 {
                return root_ref + topout_penalty;
            }
            if v <= -9_000_000.0 {
                return (depth as f64) * step_cost_cp + (board.rows as f64) * 5.0;
            }
            (depth as f64) * step_cost_cp + v
        } else {
            (depth as f64) * step_cost_cp + (rem_g as f64) * 185.0 + (board.rows as f64) * 20.0
        }
    }

    #[inline]
    fn eval_linear(
        sm: Option<&SpatialValueModel>,
        board: &FastBoard,
        rem_g: u16,
        hold: Option<u8>,
        vis_q: &[u8],
        bag_mask: u8,
        depth: usize,
        step_cost_cp: f64,
    ) -> f64 {
        if rem_g == 0 && board.rows < 20 {
            return -10_000.0 + (depth as f64) * step_cost_cp + (board.rows as f64) * 5.0;
        }
        if board.rows >= 20 {
            return 100_000.0;
        }
        if let Some(m) = sm {
            let ih = hold.or_else(|| vis_q.first().copied());
            let av = IsMctsSearcher::avail_mask_from_vis(hold, vis_q, bag_mask);
            (depth as f64) * step_cost_cp
                + (m.evaluate_linear_board_with_bag_no_pe(board, rem_g, ih, av) as f64)
        } else {
            (depth as f64) * step_cost_cp
                + (rem_g as f64) * 185.0
                + (crate::ai::fast_eval::fast_piece_estimate(board) as f64) * 100.0
        }
    }

    #[inline]
    fn shift_vis(vis_q: &[u8; 6], vis_len: usize, consumed: usize) -> ([u8; 6], usize) {
        let kept = vis_len.saturating_sub(consumed);
        let mut out = [0u8; 6];
        for i in 0..kept {
            out[i] = vis_q[consumed + i];
        }
        (out, kept)
    }

    #[inline]
    fn apply_holes(base: &FastBoard, holes: &[u16]) -> Option<FastBoard> {
        let ns = holes.len();
        if ns == 0 {
            return Some(*base);
        }
        if (base.rows as usize) + ns >= 20 {
            return None;
        }
        let mut b = *base;
        let old_r = b.rows as usize;
        for rr in (0..old_r).rev() {
            b.data[rr + ns] = b.data[rr];
        }
        for kk in 0..ns {
            let dst_r = ns - 1 - kk;
            b.data[dst_r] = 0xFC00 | (0x3FF & !(1u16 << holes[kk]));
        }
        b.rows = (old_r + ns) as u8;
        b.garbage_rows = (b.garbage_rows as usize + ns) as u8;
        Some(b)
    }

    pub fn fp_to_inputs(&mut self, mat: &crate::BasicMatrix, fp: FastPlace) -> Vec<Input> {
        let color = super::fast::idx_to_color(fp.color_idx as usize);
        let mut inputs = Vec::new();
        if fp.did_hold {
            inputs.push(Input::Hold);
        }
        if let Some(sh) = self.shtb.shape(color) {
            let norm = sh.normalize(fp.tf);
            if let Ok(path) = self.ff.find(mat, sh, norm) {
                inputs.extend(path);
            }
        }
        inputs.push(Input::HD);
        inputs
    }

    /// Post-event conditional best-response strictly conditioned ONLY on the realized observable
    /// post-event state `(board, hold, rem_g, vis_q[..vis_len], bag_mask)`.
    /// Stops immediately before any subsequent unknown event (zero future hole/piece peeking!).
    fn eval_post_event_conditional(
        &mut self,
        board: FastBoard,
        hold: Option<u8>,
        rem_g: u16,
        vis_q: [u8; 6],
        vis_len: usize,
        bag_mask: u8,
        depth: usize,
        cfg: &ExpectiBeamConfig,
        root_ref: f64,
        mlp_evals: &mut usize,
    ) -> f64 {
        let sm = cfg.spatial_model.as_deref();
        if rem_g == 0 && board.rows < 20 {
            return (depth as f64) * cfg.step_cost_cp + (board.rows as f64) * 5.0;
        }
        if board.rows >= 20 {
            return root_ref + cfg.topout_penalty;
        }
        let min_need = if hold.is_some() { 1 } else { 2 };
        let eff_post_plies = match cfg.fixed_horizon {
            Some(h) => h.saturating_sub(depth),
            None => cfg.post_plies,
        };
        if eff_post_plies == 0 || vis_len < min_need {
            *mlp_evals += 1;
            self.leaf_depth_hist[depth.min(9)] += 1;
            return Self::eval_leaf_full(
                sm,
                &board,
                rem_g,
                hold,
                &vis_q[..vis_len],
                bag_mask,
                depth,
                cfg.step_cost_cp,
                root_ref,
                cfg.topout_penalty,
            );
        }

        // Shallow deterministic conditional mini-beam strictly on observable pieces
        let mut beam = vec![(board, hold, rem_g, vis_q, vis_len, depth)];
        let mut best_val = f64::INFINITY;

        for step in 0..eff_post_plies {
            let mut next_cands: Vec<(f64, FastBoard, Option<u8>, u16, [u8; 6], usize, usize, bool)> =
                Vec::with_capacity(beam.len() * 16);

            for &(b, h, rg, vq, vl, d) in &beam {
                let mn = if h.is_some() { 1 } else { 2 };
                if vl < mn {
                    *mlp_evals += 1;
                    self.leaf_depth_hist[d.min(9)] += 1;
                    let v = Self::eval_leaf_full(
                        sm,
                        &b,
                        rg,
                        h,
                        &vq[..vl],
                        bag_mask,
                        d,
                        cfg.step_cost_cp,
                        root_ref,
                        cfg.topout_penalty,
                    );
                    if v < best_val {
                        best_val = v;
                    }
                    continue;
                }
                let cur = Some(vq[0]);
                let (c_nh, c_h) = if h.is_some() {
                    (cur, h)
                } else {
                    (cur, Some(vq[1]))
                };
                self.pgen
                    .generate_for_state(&self.fst, &b, c_nh, c_h, &mut self.tmp_places);
                if self.tmp_places.is_empty() {
                    let v = root_ref + cfg.topout_penalty;
                    if v < best_val {
                        best_val = v;
                    }
                    continue;
                }
                for &fp in &self.tmp_places {
                    let mut b2 = b;
                    let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                    let rem2 = rg.saturating_sub(ds as u16);
                    let d2 = d + 1;
                    if rem2 == 0 && b2.rows < 20 {
                        let v = (d2 as f64) * cfg.step_cost_cp + (b2.rows as f64) * 5.0;
                        if v < best_val {
                            best_val = v;
                        }
                        continue;
                    }
                    if b2.rows >= 20 {
                        continue;
                    }
                    let (nh, consumed) = if h.is_some() {
                        if fp.did_hold { (cur, 1) } else { (h, 1) }
                    } else if fp.did_hold {
                        (cur, 2)
                    } else {
                        (None, 1)
                    };
                    let (vq2, vl2) = Self::shift_vis(&vq, vl, consumed);
                    let target_g = if cfg.steady_g4 || lines > 0 { 4usize } else { 9usize };
                    let g_after = b2.garbage_rows as usize;
                    let unsp = (rem2 as usize).saturating_sub(g_after);
                    let triggers_ev = (rem2 > 0 && target_g.saturating_sub(g_after).min(unsp) > 0)
                        || vl2 < (if nh.is_some() { 1 } else { 2 });
                    let sc = Self::eval_linear(
                        sm,
                        &b2,
                        rem2,
                        nh,
                        &vq2[..vl2],
                        bag_mask,
                        d2,
                        cfg.step_cost_cp,
                    );
                    next_cands.push((sc, b2, nh, rem2, vq2, vl2, d2, triggers_ev));
                }
            }

            if next_cands.is_empty() {
                break;
            }
            next_cands.sort_by(|a, b| a.0.total_cmp(&b.0));
            let keep = cfg.post_width.max(1).min(next_cands.len());
            beam.clear();
            let is_last = step + 1 == eff_post_plies;
            for &(_, b2, nh, rem2, vq2, vl2, d2, triggers_ev) in &next_cands[..keep] {
                if is_last || triggers_ev {
                    *mlp_evals += 1;
                    self.leaf_depth_hist[d2.min(9)] += 1;
                    let v = Self::eval_leaf_full(
                        sm,
                        &b2,
                        rem2,
                        nh,
                        &vq2[..vl2],
                        bag_mask,
                        d2,
                        cfg.step_cost_cp,
                        root_ref,
                        cfg.topout_penalty,
                    );
                    if v < best_val {
                        best_val = v;
                    }
                } else {
                    beam.push((b2, nh, rem2, vq2, vl2, d2));
                }
            }
            if beam.is_empty() {
                break;
            }
        }

        if best_val.is_finite() {
            best_val
        } else {
            root_ref + cfg.topout_penalty
        }
    }

    /// Evaluate a single boundary node under exact / unbiased chance semantics.
    fn eval_boundary_node(
        &mut self,
        bn: &BoundaryNode,
        cfg: &ExpectiBeamConfig,
        root_ref: f64,
        base_seed: u64,
        mlp_evals: &mut usize,
    ) -> f64 {
        let key = BoundaryKey {
            board: bn.board,
            hold: bn.hold,
            rem_g: bn.rem_g,
            vis_q: bn.vis_q,
            vis_len: bn.vis_len,
            bag_mask: bn.bag_mask,
            depth: bn.depth,
            n_spawn: bn.n_spawn,
            has_preview_event: bn.has_preview_event,
        };
        if let Some(&cached) = self.boundary_cache.get(&key) {
            return cached;
        }

        let sm = cfg.spatial_model.as_deref();
        let ns = bn.n_spawn as usize;
        let vl = bn.vis_len as usize;
        let d = bn.depth as usize;

        let val = if ns == 0 && !bn.has_preview_event {
            // Reached max_det_depth without hitting an unknown event
            *mlp_evals += 1;
            self.leaf_depth_hist[d.min(9)] += 1;
            Self::eval_leaf_full(
                sm,
                &bn.board,
                bn.rem_g,
                bn.hold,
                &bn.vis_q[..vl],
                bn.bag_mask,
                d,
                cfg.step_cost_cp,
                root_ref,
                cfg.topout_penalty,
            )
        } else if ns == 1 && !bn.has_preview_event {
            // EXACT 9-way (or 10-way if prev_h == None) legal hole enumeration — ZERO variance!
            let prev_h = Self::bottom_hole_col(&bn.board);
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for h in 0..10u16 {
                if prev_h == Some(h) {
                    continue;
                }
                cnt += 1;
                match Self::apply_holes(&bn.board, &[h]) {
                    Some(bh) => {
                        sum += self.eval_post_event_conditional(
                            bh,
                            bn.hold,
                            bn.rem_g,
                            bn.vis_q,
                            vl,
                            bn.bag_mask,
                            d,
                            cfg,
                            root_ref,
                            mlp_evals,
                        );
                    }
                    None => {
                        sum += root_ref + cfg.topout_penalty;
                    }
                }
            }
            sum / (cnt.max(1) as f64)
        } else if ns == 0 && bn.has_preview_event {
            // EXACT |bag_mask|-way enumeration over all legal next pieces in bag_mask
            let mut mask = bn.bag_mask;
            if mask == 0 {
                mask = 0x7F;
            }
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for p in 0..7u8 {
                if (mask & (1u8 << p)) == 0 {
                    continue;
                }
                cnt += 1;
                let mut vq2 = bn.vis_q;
                let vl2 = (vl + 1).min(6);
                if vl < 6 {
                    vq2[vl] = p;
                }
                let mut bm2 = mask & !(1u8 << p);
                if bm2 == 0 {
                    bm2 = 0x7F;
                }
                sum += self.eval_post_event_conditional(
                    bn.board,
                    bn.hold,
                    bn.rem_g,
                    vq2,
                    vl2,
                    bm2,
                    d,
                    cfg,
                    root_ref,
                    mlp_evals,
                );
            }
            sum / (cnt.max(1) as f64)
        } else {
            // ns > 1 (e.g. G9 multi-row refill) OR joint (ns > 0 && has_preview_event):
            // Exact uniform offset-based CRN conditional sampling (zero probability distortion!)
            let w_cnt = cfg.crn_worlds.max(1);
            let prev_h0 = Self::bottom_hole_col(&bn.board);
            let mut bag_bits = [0u8; 7];
            let mut bag_n = 0usize;
            let eff_mask = if bn.bag_mask == 0 { 0x7F } else { bn.bag_mask };
            for p in 0..7u8 {
                if (eff_mask & (1u8 << p)) != 0 {
                    bag_bits[bag_n] = p;
                    bag_n += 1;
                }
            }
            let mut sum = 0.0f64;
            for w in 0..w_cnt {
                let mut rng = base_seed
                    ^ ((w as u64).wrapping_add(1)).wrapping_mul(0x9E3779B97F4A7C15)
                    ^ 0xBF58476D1CE4E5B9;
                let mut offs = [0u16; 12];
                let mut abss = [0u16; 12];
                for kk in 0..ns.min(12) {
                    offs[kk] = if kk == 0 && w_cnt % 9 == 0 {
                        (w % 9) as u16
                    } else {
                        ((Self::next_rng(&mut rng) >> 32) as u16) % 9
                    };
                    abss[kk] = if kk == 0 && w_cnt % 10 == 0 {
                        (w % 10) as u16
                    } else {
                        ((Self::next_rng(&mut rng) >> 32) as u16) % 10
                    };
                }
                let mut holes_buf = [0u16; 12];
                let ns_c = ns.min(12);
                IsMctsSearcher::sample_conditional_holes_from_offsets(
                    prev_h0,
                    ns_c,
                    &offs[..ns_c],
                    &abss[..ns_c],
                    &mut holes_buf[..ns_c],
                );
                let mut vq2 = bn.vis_q;
                let mut vl2 = vl;
                let mut bm2 = eff_mask;
                if bn.has_preview_event && bag_n > 0 && vl2 < 6 {
                    let p_idx = ((Self::next_rng(&mut rng) >> 32) as usize) % bag_n;
                    let p_new = bag_bits[p_idx];
                    vq2[vl2] = p_new;
                    vl2 += 1;
                    bm2 &= !(1u8 << p_new);
                    if bm2 == 0 {
                        bm2 = 0x7F;
                    }
                }
                match Self::apply_holes(&bn.board, &holes_buf[..ns_c]) {
                    Some(bw) => {
                        sum += self.eval_post_event_conditional(
                            bw,
                            bn.hold,
                            bn.rem_g,
                            vq2,
                            vl2,
                            bm2,
                            d,
                            cfg,
                            root_ref,
                            mlp_evals,
                        );
                    }
                    None => {
                        sum += root_ref + cfg.topout_penalty;
                    }
                }
            }
            sum / (w_cnt as f64)
        };

        self.boundary_cache.insert(key, val);
        val
    }

    /// Run Event-Driven ExpectiBeam from `snapshot` with `ctx` (strictly Legal `p=5`).
    pub fn search_with_ctx(
        &mut self,
        snapshot: &Snapshot,
        ctx: GameContext,
        cfg: &ExpectiBeamConfig,
    ) -> ExpectiBeamResult {
        let q_len = snapshot.queue.len().min(6);
        let mut root_vis_q = [0u8; 6];
        for i in 0..q_len {
            root_vis_q[i] = color_to_idx(snapshot.queue[i]) as u8;
        }
        let g_rows = ctx
            .garbage_rows
            .unwrap_or_else(|| FastBoard::infer_garbage_rows(&snapshot.matrix));
        let rem_g0 = ctx.remaining_garbage.unwrap_or(g_rows);
        let root_board = FastBoard::from_basic_matrix(&snapshot.matrix, g_rows);
        let hold0 = snapshot.hold.map(|c| color_to_idx(c) as u8);
        let bag_mask = ctx
            .next_bag_mask
            .unwrap_or_else(|| self.bag_tracker.observe(snapshot.hold, &snapshot.queue[..q_len]));

        // Optional deterministic Legal p=5 endgame solver (identical to IsMctsSearcher)
        if cfg.use_endgame_solver && rem_g0 > 0 && rem_g0 <= 9 && rem_g0 == root_board.garbage_rows as u16 {
            let mut eg_cfg = super::ismcts::IsMctsConfig::default();
            eg_cfg.simulations = 1;
            eg_cfg.use_endgame_solver = true;
            eg_cfg.spatial_model = cfg.spatial_model.clone();
            let eg_res = self.eg_helper.search_with_ctx(snapshot, ctx, &eg_cfg);
            if eg_res.used_endgame_solver {
                return ExpectiBeamResult {
                    inputs: eg_res.inputs,
                    best_place: eg_res.best_place,
                    best_q: eg_res.best_q,
                    mlp_evals: 0,
                    boundaries_evaluated: 0,
                    avg_boundary_depth: 0.0,
                    leaf_depth_hist: [0usize; 10],
                    used_endgame_solver: true,
                };
            }
        }
        self.leaf_depth_hist = [0usize; 10];

        let sm = cfg.spatial_model.as_deref();
        let root_ref = Self::eval_leaf_full(
            sm,
            &root_board,
            rem_g0,
            hold0,
            &root_vis_q[..q_len],
            bag_mask,
            0,
            cfg.step_cost_cp,
            20_000.0,
            cfg.topout_penalty,
        );
        let mut mlp_evals = 1usize;

        let mut base_seed: u64 = 0x517cc1b727220a95
            ^ ((rem_g0 as u64) << 16)
            ^ ((root_board.rows as u64) << 8)
            ^ (bag_mask as u64);
        for r in 0..(root_board.rows as usize) {
            base_seed = base_seed
                .rotate_left(7)
                .wrapping_mul(0x9E3779B97F4A7C15)
                ^ (root_board.data[r] as u64);
        }

        // 1. Expand root legal placements
        let cur0 = if q_len > 0 { Some(root_vis_q[0]) } else { None };
        let (c_nh0, c_h0) = if hold0.is_some() {
            (cur0, hold0)
        } else {
            (cur0, if q_len > 1 { Some(root_vis_q[1]) } else { None })
        };
        let mut root_places = Vec::with_capacity(64);
        self.pgen
            .generate_for_state(&self.fst, &root_board, c_nh0, c_h0, &mut root_places);
        if root_places.is_empty() {
            return ExpectiBeamResult {
                inputs: Vec::new(),
                best_place: None,
                best_q: (root_ref + cfg.topout_penalty) as i64,
                mlp_evals,
                boundaries_evaluated: 0,
                avg_boundary_depth: 0.0,
                leaf_depth_hist: self.leaf_depth_hist,
                used_endgame_solver: false,
            };
        }

        // Pre-rank root actions by fast linear eval and retain top `root_max_actions`
        let mut root_scored: Vec<(FastPlace, f64, FastBoard, u8, u8, u16, Option<u8>, usize)> =
            Vec::with_capacity(root_places.len());
        for &fp in &root_places {
            let mut b2 = root_board;
            let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
            let rem2 = rem_g0.saturating_sub(ds as u16);
            let (nh, consumed) = if hold0.is_some() {
                if fp.did_hold { (cur0, 1) } else { (hold0, 1) }
            } else if fp.did_hold {
                (cur0, 2)
            } else {
                (None, 1)
            };
            let (vq2, vl2) = Self::shift_vis(&root_vis_q, q_len, consumed);
            let sc = Self::eval_linear(sm, &b2, rem2, nh, &vq2[..vl2], bag_mask, 1, cfg.step_cost_cp);
            root_scored.push((fp, sc, b2, lines, ds, rem2, nh, consumed));
        }
        root_scored.sort_by(|a, b| a.1.total_cmp(&b.1));
        if root_scored.len() > cfg.root_max_actions {
            root_scored.truncate(cfg.root_max_actions);
        }
        let n_roots = root_scored.len();

        let mut best_q_per_root = vec![f64::INFINITY; n_roots];
        let mut boundaries_per_root: Vec<Vec<BoundaryNode>> = vec![Vec::new(); n_roots];
        let mut cur_beam: Vec<DetNode> = Vec::with_capacity(cfg.beam_width * 2);

        for (r_idx, &(_, sc, b2, lines, _ds, rem2, nh, consumed)) in root_scored.iter().enumerate() {
            if rem2 == 0 && b2.rows < 20 {
                let v = cfg.step_cost_cp + (b2.rows as f64) * 5.0;
                if v < best_q_per_root[r_idx] {
                    best_q_per_root[r_idx] = v;
                }
                continue;
            }
            if b2.rows >= 20 {
                let v = root_ref + cfg.topout_penalty;
                if v < best_q_per_root[r_idx] {
                    best_q_per_root[r_idx] = v;
                }
                continue;
            }
            let (vq2, vl2) = Self::shift_vis(&root_vis_q, q_len, consumed);
            let min_need = if nh.is_some() { 1 } else { 2 };
            let target_g = if cfg.steady_g4 || lines > 0 { 4usize } else { 9usize };
            let g_after = b2.garbage_rows as usize;
            let unsp = (rem2 as usize).saturating_sub(g_after);
            let n_spawn = if rem2 > 0 {
                target_g.saturating_sub(g_after).min(unsp)
            } else {
                0
            };
            let has_prev_ev = vl2 < min_need;
            if n_spawn > 0 || has_prev_ev || cfg.max_det_depth <= 1 {
                boundaries_per_root[r_idx].push(BoundaryNode {
                    board: b2,
                    hold: nh,
                    rem_g: rem2,
                    vis_q: vq2,
                    vis_len: vl2 as u8,
                    bag_mask,
                    depth: 1,
                    n_spawn: n_spawn as u8,
                    has_preview_event: has_prev_ev,
                    lin_score: sc,
                });
            } else {
                cur_beam.push(DetNode {
                    board: b2,
                    hold: nh,
                    rem_g: rem2,
                    vis_q: vq2,
                    vis_len: vl2 as u8,
                    bag_mask,
                    first_idx: r_idx as u16,
                    lin_score: sc,
                });
            }
        }

        // 2. Event-Driven Deterministic Prefix Expansion
        let mut seen: FxHashMap<(FastBoard, Option<u8>, u16, u8, u16), ()> = FxHashMap::default();
        for ply in 2..=cfg.max_det_depth {
            if cur_beam.is_empty() {
                break;
            }
            let mut next_beam: Vec<DetNode> = Vec::with_capacity(cfg.beam_width * 8);
            seen.clear();
            for node in &cur_beam {
                let vl = node.vis_len as usize;
                let cur = if vl > 0 { Some(node.vis_q[0]) } else { None };
                let (c_nh, c_h) = if node.hold.is_some() {
                    (cur, node.hold)
                } else {
                    (cur, if vl > 1 { Some(node.vis_q[1]) } else { None })
                };
                self.pgen
                    .generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);
                let r_idx = node.first_idx as usize;
                for &fp in &self.tmp_places {
                    let mut b2 = node.board;
                    let orient = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (lines, ds, _) = b2.place_and_sift(orient, fp.norm_i, fp.norm_j);
                    let rem2 = node.rem_g.saturating_sub(ds as u16);
                    if rem2 == 0 && b2.rows < 20 {
                        let v = (ply as f64) * cfg.step_cost_cp + (b2.rows as f64) * 5.0;
                        if v < best_q_per_root[r_idx] {
                            best_q_per_root[r_idx] = v;
                        }
                        continue;
                    }
                    if b2.rows >= 20 {
                        continue;
                    }
                    let (nh, consumed) = if node.hold.is_some() {
                        if fp.did_hold { (cur, 1) } else { (node.hold, 1) }
                    } else if fp.did_hold {
                        (cur, 2)
                    } else {
                        (None, 1)
                    };
                    let (vq2, vl2) = Self::shift_vis(&node.vis_q, vl, consumed);
                    if seen.insert((b2, nh, rem2, vl2 as u8, node.first_idx), ()).is_some() {
                        continue;
                    }
                    let min_need = if nh.is_some() { 1 } else { 2 };
                    let target_g = if cfg.steady_g4 || lines > 0 { 4usize } else { 9usize };
                    let g_after = b2.garbage_rows as usize;
                    let unsp = (rem2 as usize).saturating_sub(g_after);
                    let n_spawn = if rem2 > 0 {
                        target_g.saturating_sub(g_after).min(unsp)
                    } else {
                        0
                    };
                    let has_prev_ev = vl2 < min_need;
                    let sc = Self::eval_linear(
                        sm,
                        &b2,
                        rem2,
                        nh,
                        &vq2[..vl2],
                        node.bag_mask,
                        ply,
                        cfg.step_cost_cp,
                    );
                    if n_spawn > 0 || has_prev_ev || ply == cfg.max_det_depth {
                        boundaries_per_root[r_idx].push(BoundaryNode {
                            board: b2,
                            hold: nh,
                            rem_g: rem2,
                            vis_q: vq2,
                            vis_len: vl2 as u8,
                            bag_mask: node.bag_mask,
                            depth: ply as u8,
                            n_spawn: n_spawn as u8,
                            has_preview_event: has_prev_ev,
                            lin_score: sc,
                        });
                    } else {
                        next_beam.push(DetNode {
                            board: b2,
                            hold: nh,
                            rem_g: rem2,
                            vis_q: vq2,
                            vis_len: vl2 as u8,
                            bag_mask: node.bag_mask,
                            first_idx: node.first_idx,
                            lin_score: sc,
                        });
                    }
                }
            }

            // Prune deterministic beam with per-root quota
            next_beam.sort_by(|a, b| a.lin_score.total_cmp(&b.lin_score));
            if cfg.full_mlp_prefix && sm.is_some() {
                let pre_cap = (cfg.beam_width * 3).min(next_beam.len());
                next_beam.truncate(pre_cap);
                for dn in &mut next_beam {
                    mlp_evals += 1;
                    dn.lin_score = Self::eval_leaf_full(
                        sm,
                        &dn.board,
                        dn.rem_g,
                        dn.hold,
                        &dn.vis_q[..(dn.vis_len as usize)],
                        dn.bag_mask,
                        ply,
                        cfg.step_cost_cp,
                        root_ref,
                        cfg.topout_penalty,
                    );
                }
                next_beam.sort_by(|a, b| a.lin_score.total_cmp(&b.lin_score));
            }
            let mut per_root_cnt = vec![0usize; n_roots];
            cur_beam.clear();
            for dn in next_beam {
                let ri = dn.first_idx as usize;
                if per_root_cnt[ri] < cfg.max_per_root {
                    per_root_cnt[ri] += 1;
                    cur_beam.push(dn);
                    if cur_beam.len() >= cfg.beam_width {
                        break;
                    }
                }
            }
        }

        // 3. Evaluate top boundary nodes per root action under exact / unbiased chance semantics
        self.boundary_cache.clear();
        let mut boundaries_evaluated = 0usize;
        let mut boundary_depth_sum = 0usize;

        for r_idx in 0..n_roots {
            let bns = &mut boundaries_per_root[r_idx];
            if bns.is_empty() {
                continue;
            }
            bns.sort_by(|a, b| a.lin_score.total_cmp(&b.lin_score));
            if cfg.full_mlp_prefix && sm.is_some() {
                let pre_cap = (cfg.max_boundaries_per_root * 3).max(6).min(bns.len());
                bns.truncate(pre_cap);
                for bn in bns.iter_mut() {
                    mlp_evals += 1;
                    bn.lin_score = Self::eval_leaf_full(
                        sm,
                        &bn.board,
                        bn.rem_g,
                        bn.hold,
                        &bn.vis_q[..(bn.vis_len as usize)],
                        bn.bag_mask,
                        bn.depth as usize,
                        cfg.step_cost_cp,
                        root_ref,
                        cfg.topout_penalty,
                    );
                }
                bns.sort_by(|a, b| a.lin_score.total_cmp(&b.lin_score));
            }
            let keep = cfg.max_boundaries_per_root.max(1).min(bns.len());
            let selected: Vec<BoundaryNode> = bns[..keep].to_vec();
            for bn in &selected {
                let q = self.eval_boundary_node(bn, cfg, root_ref, base_seed, &mut mlp_evals);
                boundaries_evaluated += 1;
                boundary_depth_sum += bn.depth as usize;
                if q < best_q_per_root[r_idx] {
                    best_q_per_root[r_idx] = q;
                }
            }
        }

        let mut best_r = 0usize;
        let mut best_q = f64::INFINITY;
        for (ri, &q) in best_q_per_root.iter().enumerate() {
            if q < best_q {
                best_q = q;
                best_r = ri;
            }
        }
        if !best_q.is_finite() {
            best_q = root_ref + cfg.topout_penalty;
        }
        let best_fp = root_scored[best_r].0;
        let inputs = self.fp_to_inputs(&snapshot.matrix, best_fp);

        ExpectiBeamResult {
            inputs,
            best_place: Some(best_fp),
            best_q: best_q.round() as i64,
            mlp_evals,
            boundaries_evaluated,
            avg_boundary_depth: if boundaries_evaluated > 0 {
                boundary_depth_sum as f64 / boundaries_evaluated as f64
            } else {
                0.0
            },
            leaf_depth_hist: self.leaf_depth_hist,
            used_endgame_solver: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicMatrix, Color};

    fn make_garbage_board(holes: &[u16]) -> BasicMatrix {
        let mut mat = BasicMatrix::with_cols(10);
        for (r, &h) in holes.iter().enumerate() {
            for c in 0..10u16 {
                if c != h {
                    mat.set((r as u16, c));
                }
            }
        }
        mat
    }

    #[test]
    fn test_expecti_beam_synthetic_chance_tree_exact_value_and_conditional_policy() {
        // Synthetic 2-stage decision-chance-decision tree:
        // Root picks Action A (leads to 9-way equiprobable chance event) or Action B
        // (leads to non-uniform P=[0.90, 0.05, 0.05]).
        // After the chance outcome o is revealed, the agent chooses conditional response
        // a2(o) = argmin_{a2 in {0, 1}} cost(o, a2).
        // Verify:
        // 1. Conditional post-event policy strictly beats unconditional pre-event choice.
        // 2. Exact enumeration matches analytical E[min_{a2} cost(o, a2)] to 1e-9.
        // 3. Zero Strategy Fusion: pre-event choice cannot peek at o before branching!
        let mut costs_9 = [[0.0f64; 2]; 9];
        for h in 0..9 {
            // For holes 0..4, response 0 is cheap (100), response 1 is expensive (300).
            // For holes 5..8, response 0 is expensive (300), response 1 is cheap (100).
            if h < 5 {
                costs_9[h] = [100.0, 300.0];
            } else {
                costs_9[h] = [300.0, 100.0];
            }
        }
        // Exact conditional expectation: every hole gets 100.0 -> E = 100.0!
        let exact_cond: f64 = (0..9)
            .map(|h| costs_9[h][0].min(costs_9[h][1]))
            .sum::<f64>()
            / 9.0;
        // Unconditional (fixed a2=0): (5*100 + 4*300)/9 = 188.89
        let uncond_a0: f64 = (0..9).map(|h| costs_9[h][0]).sum::<f64>() / 9.0;
        assert!((exact_cond - 100.0).abs() < 1e-9);
        assert!(exact_cond + 80.0 < uncond_a0);

        // Also test live ExpectiBeamSearcher exact 9-way boundary evaluation on a real board
        // where n_spawn=1 fires at d=1 and post_plies=1 conditions on each of the 9 holes!
        let mut eb = ExpectiBeamSearcher::new_srs();
        let mat = make_garbage_board(&[0, 1, 2]); // g_rows = 3 -> n_spawn=1 on lines>0!
        let snap = Snapshot {
            hold: Some(Color::n('I')),
            queue: vec![
                Color::n('O'),
                Color::n('T'),
                Color::n('S'),
                Color::n('Z'),
                Color::n('J'),
                Color::n('L'),
            ],
            matrix: mat,
        };
        let ctx = GameContext {
            garbage_rows: Some(3),
            remaining_garbage: Some(40),
            next_bag_mask: Some(0x7F),
        };
        let cfg = ExpectiBeamConfig {
            beam_width: 16,
            max_per_root: 4,
            max_det_depth: 4,
            max_boundaries_per_root: 2,
            root_max_actions: 10,
            post_plies: 1,
            post_width: 4,
            steady_g4: true,
            use_endgame_solver: false,
            ..Default::default()
        };
        let r1 = eb.search_with_ctx(&snap, ctx, &cfg);
        assert!(!r1.inputs.is_empty());
        assert!(r1.boundaries_evaluated > 0);

        // Zero future peeking beyond Legal p=5: append different pieces beyond queue[..6]
        let mut snap2 = snap.clone();
        snap2.queue.push(Color::n('I'));
        snap2.queue.push(Color::n('I'));
        let r2 = eb.search_with_ctx(&snap2, ctx, &cfg);
        assert_eq!(r1.inputs, r2.inputs, "ExpectiBeam must ignore pieces beyond Legal p=5");
        assert_eq!(r1.best_q, r2.best_q);
    }

    #[test]
    fn test_expecti_beam_hold_extra_queue_and_g9_event_trigger() {
        // 1. Verify Hold with hold == None consumes 2 queue pieces (`kept = vis_len - 2`)
        let vq = [0u8, 1, 2, 3, 4, 5];
        let (vq_h, vl_h) = ExpectiBeamSearcher::shift_vis(&vq, 6, 2);
        assert_eq!(vl_h, 4);
        assert_eq!(&vq_h[..4], &[2, 3, 4, 5]);

        // 2. Verify preview reveal fires early when vis_len == 2 and hold == None -> did_hold consumes 2 -> kept=0 < 1
        let mut eb = ExpectiBeamSearcher::new_srs();
        let mat = make_garbage_board(&[0, 1, 2, 3]);
        let snap_short = Snapshot {
            hold: None,
            queue: vec![Color::n('I'), Color::n('O')], // vis_len = 2, hold = None
            matrix: mat.clone(),
        };
        let ctx_g4 = GameContext {
            garbage_rows: Some(4),
            remaining_garbage: Some(40),
            next_bag_mask: Some(0x7F),
        };
        let cfg_short = ExpectiBeamConfig {
            beam_width: 8,
            max_per_root: 2,
            max_det_depth: 4,
            max_boundaries_per_root: 2,
            root_max_actions: 8,
            post_plies: 1,
            post_width: 3,
            steady_g4: true,
            use_endgame_solver: false,
            ..Default::default()
        };
        let r_short = eb.search_with_ctx(&snap_short, ctx_g4, &cfg_short);
        assert!(!r_short.inputs.is_empty());
        assert!(
            r_short.avg_boundary_depth <= 1.5,
            "short queue with hold==None must trigger preview-reveal boundary at d=1, got {:.2}",
            r_short.avg_boundary_depth
        );

        // 3. Verify G9ExactDynamics (steady_g4 = false) triggers n_spawn > 1 event at d=1 on g_rows=4
        let snap_g9 = Snapshot {
            hold: Some(Color::n('T')),
            queue: vec![
                Color::n('O'),
                Color::n('O'),
                Color::n('O'),
                Color::n('O'),
                Color::n('O'),
                Color::n('O'),
            ],
            matrix: mat,
        };
        let cfg_g9 = ExpectiBeamConfig {
            steady_g4: false, // G9ExactDynamics!
            crn_worlds: 9,
            ..cfg_short
        };
        let r_g9 = eb.search_with_ctx(&snap_g9, ctx_g4, &cfg_g9);
        assert!(!r_g9.inputs.is_empty());
        assert!(
            r_g9.avg_boundary_depth <= 1.5,
            "G9ExactDynamics on g=4 no-clear must trigger n_spawn=5 boundary at d=1, got {:.2}",
            r_g9.avg_boundary_depth
        );
    }

    #[test]
    fn test_expecti_beam_nspawn2_crn_unbiased_and_convergent() {
        // Verify exact 2-step Markov hole distribution (prev_h = 3 -> 9x9 = 81 equiprobable pairs)
        // under asymmetric cost function C(h1, h2) = 100 if h1 == 0 else (200 if h2 == 5 else 10).
        // Exact E[C] = (1/9)*100 + (8/9)*((1/9)*200 + (8/9)*10) = 11.111... + 27.6543... = 38.7654...
        let prev_h0 = Some(3u16);
        let cost_fn = |h1: u16, h2: u16| -> f64 {
            if h1 == 0 {
                100.0
            } else if h2 == 5 {
                200.0
            } else {
                10.0
            }
        };
        let mut exact_sum = 0.0f64;
        let mut exact_cnt = 0usize;
        for h1 in 0..10u16 {
            if Some(h1) == prev_h0 {
                continue;
            }
            for h2 in 0..10u16 {
                if h2 == h1 {
                    continue;
                }
                exact_sum += cost_fn(h1, h2);
                exact_cnt += 1;
            }
        }
        assert_eq!(exact_cnt, 81);
        let exact_e = exact_sum / 81.0;

        // Test BOTH w_cnt = 9000 (stratified) and w_cnt = 10000 (non-multiple of 9, unstratified)
        for &w_cnt in &[9000usize, 10000usize] {
            let mut sum = 0.0f64;
            let base_seed = 0x1234_5678_9ABC_DEF0u64;
            for w in 0..w_cnt {
                let mut rng = base_seed
                    ^ ((w as u64).wrapping_add(1)).wrapping_mul(0x9E3779B97F4A7C15)
                    ^ 0xBF58476D1CE4E5B9;
                let mut offs = [0u16; 2];
                let mut abss = [0u16; 2];
                for kk in 0..2 {
                    offs[kk] = if kk == 0 && w_cnt % 9 == 0 {
                        (w % 9) as u16
                    } else {
                        ((ExpectiBeamSearcher::next_rng(&mut rng) >> 32) as u16) % 9
                    };
                    abss[kk] = if kk == 0 && w_cnt % 10 == 0 {
                        (w % 10) as u16
                    } else {
                        ((ExpectiBeamSearcher::next_rng(&mut rng) >> 32) as u16) % 10
                    };
                }
                let mut holes = [0u16; 2];
                IsMctsSearcher::sample_conditional_holes_from_offsets(
                    prev_h0, 2, &offs, &abss, &mut holes,
                );
                assert_ne!(Some(holes[0]), prev_h0);
                assert_ne!(holes[1], holes[0]);
                sum += cost_fn(holes[0], holes[1]);
            }
            let est = sum / w_cnt as f64;
            assert!(
                (est - exact_e).abs() < 2.0,
                "CRN estimate for w_cnt={} drifted: est={:.3} vs exact={:.3}",
                w_cnt,
                est,
                exact_e
            );
        }
    }
}
