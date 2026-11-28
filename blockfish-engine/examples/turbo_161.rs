use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, idx_to_color, FastBoard, FastPlace, FastPlaceGen, FastShapeTable},
        BagTracker, Snapshot, SpatialValueModel,
    },
    srs_shapes, FinesseFinder, Input, ShapeTable, StackerExt as _,
};
use std::sync::Arc;
use std::time::Instant;

const N_FEAT: usize = 16;

/// Sensible physical prior weights for 30ns pure-bitboard downstack evaluation (centipieces, lower=better).
const DEFAULT_W: [f32; N_FEAT] = [
    130.79, // 0: rem_garbage
    99.07,  // 1: nds_used inside lookahead
    9.03,   // 2: stack_cells
    53.03,  // 3: covered_holes
    23.52,  // 4: blocks_over_holes
    41.78,  // 5: h1_blocks
    76.48,  // 6: h1_covered (binary)
    16.16,  // 7: h2_blocks
    6.79,   // 8: h3_blocks
    31.11,  // 9: h1_narrow
    12.97,  // 10: bumpiness
    9.18,   // 11: row_transitions
    9.07,   // 12: col_transitions
    10.32,  // 13: max_h
    33.39,  // 14: over12_sq
    -31.03, // 15: row_g_near_full
];

/// Ultra-fast (~30ns) pure-bitboard 100L Cheese Race evaluator.
/// Zero heap allocations, zero sparse-feature loops, zero MLP calls.
#[inline]
fn fast_bitboard_eval(b: &FastBoard, rem_g: u16, nds_used: u16, w: &[f32; N_FEAT]) -> f32 {
    let g = b.garbage_rows as usize;
    let n = b.rows as usize;

    let mut stack_cells = 0u32;
    let mut covered_holes = 0u32;
    let mut blocks_over_holes = 0u32;
    let mut row_trans = 0u32;
    let mut col_trans = 0u32;
    let mut above_mask = 0u16;
    let mut prev_bits = 0u16;
    let mut col_h = [0u8; 10];
    let mut holes_col_mask = 0u16;

    // Top-down scan over stack rows (g..n)
    let mut r = n;
    while r > g {
        r -= 1;
        let bits = b.data[r] & 0x3FF;
        stack_cells += bits.count_ones();

        // Update column heights for newly seen highest filled cells
        let new_cols = bits & !above_mask;
        if new_cols != 0 {
            let mut m = new_cols;
            let h_val = (r + 1) as u8;
            while m != 0 {
                let c = m.trailing_zeros() as usize;
                col_h[c] = h_val;
                m &= m - 1;
            }
        }

        let rholes = (!bits & 0x3FF) & above_mask;
        if rholes != 0 {
            covered_holes += rholes.count_ones();
            holes_col_mask |= rholes;
        }
        above_mask |= bits;

        let padded = (bits << 1) | 1 | (1 << 11);
        row_trans += ((padded ^ (padded >> 1)) & 0x7FF).count_ones();
        col_trans += (bits ^ prev_bits).count_ones();
        prev_bits = bits;
    }

    // Approximate blocks_over_holes: count stack cells in columns that have covered holes
    if holes_col_mask != 0 {
        for r2 in g..n {
            blocks_over_holes += (b.data[r2] & holes_col_mask).count_ones();
        }
    }

    // Fill col_h for columns with no stack above garbage
    let mut max_h = g as u8;
    for c in 0..10 {
        if col_h[c] == 0 {
            // Check top garbage row
            let mut h = g as u8;
            while h > 0 && ((b.data[(h - 1) as usize] >> c) & 1) == 0 {
                h -= 1;
            }
            col_h[c] = h;
        }
        if col_h[c] > max_h {
            max_h = col_h[c];
        }
    }

    // Bumpiness
    let mut bump = 0u32;
    for c in 0..9 {
        bump += (col_h[c] as i32 - col_h[c + 1] as i32).unsigned_abs();
    }

    // Garbage hole columns h1, h2, h3
    let mut h1_blocks = 0u32;
    let mut h1_narrow = 0.0f32;
    let mut h2_blocks = 0u32;
    let mut h3_blocks = 0u32;
    if g > 0 {
        let g1_empty = (!b.data[g - 1]) & 0x3FF;
        if g1_empty != 0 {
            let c1 = g1_empty.trailing_zeros() as usize;
            let bit1 = 1u16 << c1;
            for r2 in g..n {
                if (b.data[r2] & bit1) != 0 {
                    h1_blocks += 1;
                }
            }
            let h_c = col_h[c1] as i32;
            let l_h = if c1 == 0 { 20 } else { col_h[c1 - 1] as i32 };
            let r_h = if c1 == 9 { 20 } else { col_h[c1 + 1] as i32 };
            if (l_h - h_c).min(r_h - h_c) >= 3 {
                h1_narrow = 1.0;
            }
        }
        if g > 1 {
            let g2_empty = (!b.data[g - 2]) & 0x3FF;
            if g2_empty != 0 {
                let c2 = g2_empty.trailing_zeros() as usize;
                let bit2 = 1u16 << c2;
                for r2 in g..n {
                    if (b.data[r2] & bit2) != 0 {
                        h2_blocks += 1;
                    }
                }
            }
        }
        if g > 2 {
            let g3_empty = (!b.data[g - 3]) & 0x3FF;
            if g3_empty != 0 {
                let c3 = g3_empty.trailing_zeros() as usize;
                let bit3 = 1u16 << c3;
                for r2 in g..n {
                    if (b.data[r2] & bit3) != 0 {
                        h3_blocks += 1;
                    }
                }
            }
        }
    }

    let over12 = (max_h as i32 - 12).max(0) as f32;
    let row_g_near = if n > g {
        let cnt = (b.data[g] & 0x3FF).count_ones();
        if cnt == 9 {
            1.0
        } else if cnt == 8 {
            0.5
        } else {
            0.0
        }
    } else {
        0.0
    };

    w[0] * (rem_g as f32)
        + w[1] * (nds_used as f32)
        + w[2] * (stack_cells as f32)
        + w[3] * (covered_holes as f32)
        + w[4] * (blocks_over_holes as f32)
        + w[5] * (h1_blocks as f32)
        + w[6] * (if h1_blocks > 0 { 1.0 } else { 0.0 })
        + w[7] * (h2_blocks as f32)
        + w[8] * (h3_blocks as f32)
        + w[9] * h1_narrow
        + w[10] * (bump as f32)
        + w[11] * (row_trans as f32)
        + w[12] * (col_trans as f32)
        + w[13] * (max_h as f32)
        + w[14] * (over12 * over12)
        + w[15] * row_g_near
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline]
fn next_normal(rng: &mut u64) -> f32 {
    let u1 = (((splitmix64(rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
    let u2 = ((splitmix64(rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// Exact `block-stacker` G9 spawn from a pre-sampled hole stream (CRN across actions).
#[inline]
fn spawn_from_stream(
    b: &mut FastBoard,
    rem_g: u16,
    lines_cleared: u8,
    unspawned0: usize,
    holes: &[u16],
) -> bool {
    let min_h = 4usize;
    let max_h = 9usize;
    let target = if lines_cleared == 0 {
        max_h.min(rem_g as usize)
    } else {
        min_h.min(rem_g as usize)
    };
    let cur_g = b.garbage_rows as usize;
    if cur_g >= target {
        return b.rows < 20;
    }
    let add = target - cur_g;
    if (b.rows as usize) + add >= 20 {
        return false;
    }
    let already_spawned_after_root = unspawned0.saturating_sub(rem_g.saturating_sub(b.garbage_rows as u16) as usize);
    let mut r = b.rows as usize;
    while r > 0 {
        r -= 1;
        b.data[r + add] = b.data[r];
    }
    for k in 0..add {
        let idx = (already_spawned_after_root + k).min(holes.len() - 1);
        b.data[add - 1 - k] = holes[idx];
    }
    b.rows += add as u8;
    b.garbage_rows += add as u8;
    true
}

/// Sample a legal 7-bag future piece queue extending `vis_q` to `need_len`, plus non-repeating hole stream.
fn sample_crn_world(
    vis_q: &[u8],
    bag_mask0: u8,
    prev_hole0: Option<u8>,
    need_len: usize,
    rng: &mut u64,
) -> (Vec<u8>, Vec<u8>, Vec<u16>) {
    let mut wq = Vec::with_capacity(need_len);
    let mut wbags = Vec::with_capacity(need_len);
    let mut bag = if bag_mask0 == 0 { 0x7F } else { bag_mask0 };
    for &p in vis_q {
        wq.push(p);
        wbags.push(bag);
    }
    while wq.len() < need_len {
        if bag == 0 {
            bag = 0x7F;
        }
        let cnt = bag.count_ones() as usize;
        let pick = (splitmix64(rng) as usize) % cnt;
        let mut rem = pick;
        let mut chosen = 0u8;
        for c in 0..7u8 {
            if (bag & (1 << c)) != 0 {
                if rem == 0 {
                    chosen = c;
                    break;
                }
                rem -= 1;
            }
        }
        bag &= !(1 << chosen);
        if bag == 0 {
            bag = 0x7F;
        }
        wq.push(chosen);
        wbags.push(bag);
    }
    let mut holes = Vec::with_capacity(32);
    let mut prev = prev_hole0;
    for _ in 0..32 {
        let h = if let Some(ph) = prev {
            let mut c = (splitmix64(rng) % 9) as u8;
            if c >= ph {
                c += 1;
            }
            c
        } else {
            (splitmix64(rng) % 10) as u8
        };
        prev = Some(h);
        // Must include EMPTY_ROW high bits (0xFC00) so filling column `h` produces FULL_ROW (0xFFFF)!
        holes.push(0xFFFFu16 & !(1u16 << h));
    }
    (wq, wbags, holes)
}

#[derive(Clone, Copy)]
struct BeamNode {
    board: FastBoard,
    held: Option<u8>,
    qc: u8,
    rem_g: u16,
    nds: u16,
    first_root: u16,
    score: f32,
}

struct TurboSearcher {
    fst: FastShapeTable,
    shtb: ShapeTable,
    pgen: FastPlaceGen,
    ff: FinesseFinder,
    tmp_places: Vec<FastPlace>,
}

impl TurboSearcher {
    fn new() -> Self {
        Self {
            fst: FastShapeTable::new_srs(),
            shtb: srs_shapes(),
            pgen: FastPlaceGen::new(),
            ff: FinesseFinder::new(),
            tmp_places: Vec::with_capacity(128),
        }
    }

    fn reconstruct_inputs(&mut self, snap: &Snapshot, fp: FastPlace) -> Vec<Input> {
        let mut inputs = Vec::with_capacity(16);
        if fp.did_hold {
            inputs.push(Input::Hold);
        }
        let color = idx_to_color(fp.color_idx as usize);
        if let Some(sr) = self.shtb.shape(color) {
            let norm = sr.normalize(fp.tf);
            if let Ok(path) = self.ff.find(&snap.matrix, sr, norm) {
                inputs.extend(path);
            }
        }
        inputs.push(Input::HD);
        inputs
    }

    /// Pure deterministic Legal Next-5 exact-clear endgame solver when all remaining garbage is visible.
    fn solve_endgame(
        &mut self,
        root_board: &FastBoard,
        hold0: Option<u8>,
        vis_q: &[u8],
        rem_g0: u16,
    ) -> Option<FastPlace> {
        if rem_g0 == 0 || rem_g0 > 9 || rem_g0 != (root_board.garbage_rows as u16) {
            return None;
        }
        let q_len = vis_q.len();
        let cur0 = vis_q.first().copied();
        let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };
        let mut root_places = Vec::new();
        self.pgen.generate_for_state(&self.fst, root_board, cur0, c_h0, &mut root_places);
        if root_places.is_empty() {
            return None;
        }
        let mut beam: Vec<BeamNode> = Vec::with_capacity(64);
        for (ri, &fp) in root_places.iter().enumerate() {
            let mut b = *root_board;
            let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (_, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
            if b.rows >= 20 {
                continue;
            }
            let rem = rem_g0.saturating_sub(ds as u16);
            if rem == 0 {
                return Some(fp);
            }
            let (held, qc) = if hold0.is_some() {
                if fp.did_hold { (cur0, 1u8) } else { (hold0, 1u8) }
            } else if fp.did_hold {
                (cur0, 2u8)
            } else {
                (None, 1u8)
            };
            beam.push(BeamNode {
                board: b,
                held,
                qc,
                rem_g: rem,
                nds: 0,
                first_root: ri as u16,
                score: (rem as f32) * 100.0 + (b.rows as f32) * 5.0,
            });
        }
        let mut next: Vec<BeamNode> = Vec::with_capacity(256);
        for _step in 1..q_len {
            next.clear();
            for node in &beam {
                let qc = node.qc as usize;
                let c_nh = vis_q.get(qc).copied();
                let c_h = if node.held.is_some() { node.held } else { vis_q.get(qc + 1).copied() };
                if c_nh.is_none() && c_h.is_none() {
                    continue;
                }
                self.pgen.generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);
                for &fp in &self.tmp_places {
                    let mut b = node.board;
                    let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (_, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
                    if b.rows >= 20 {
                        continue;
                    }
                    let rem = node.rem_g.saturating_sub(ds as u16);
                    if rem == 0 {
                        return Some(root_places[node.first_root as usize]);
                    }
                    let (held, nqc) = if node.held.is_some() {
                        if fp.did_hold { (c_nh, (qc + 1) as u8) } else { (node.held, (qc + 1) as u8) }
                    } else if fp.did_hold {
                        (c_nh, (qc + 2) as u8)
                    } else {
                        (None, (qc + 1) as u8)
                    };
                    next.push(BeamNode {
                        board: b,
                        held,
                        qc: nqc,
                        rem_g: rem,
                        nds: 0,
                        first_root: node.first_root,
                        score: (rem as f32) * 100.0 + (b.rows as f32) * 5.0,
                    });
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
            next.truncate(48);
            std::mem::swap(&mut beam, &mut next);
        }
        None
    }

    /// Pure bitboard Next-5 beam search (ultra-fast ~0.15s/game, zero BC-4).
    fn search_pure_bitboard(
        &mut self,
        snap: &Snapshot,
        g_rows: u16,
        rem_g0: u16,
        w: &[f32; N_FEAT],
        beam_w: usize,
    ) -> Vec<Input> {
        let root_board = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
        let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
        let vis_q: Vec<u8> = snap.queue.iter().take(6).map(|&c| color_to_idx(c) as u8).collect();
        if let Some(fp) = self.solve_endgame(&root_board, hold0, &vis_q, rem_g0) {
            return self.reconstruct_inputs(snap, fp);
        }
        let q_len = vis_q.len();
        let cur0 = vis_q.first().copied();
        let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };
        let mut root_places = Vec::new();
        self.pgen.generate_for_state(&self.fst, &root_board, cur0, c_h0, &mut root_places);
        if root_places.is_empty() {
            return Vec::new();
        }
        let mut beam: Vec<BeamNode> = Vec::with_capacity(root_places.len());
        for (ri, &fp) in root_places.iter().enumerate() {
            let mut b = root_board;
            let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
            if b.rows >= 20 {
                continue;
            }
            let rem = rem_g0.saturating_sub(ds as u16);
            if rem == 0 {
                return self.reconstruct_inputs(snap, fp);
            }
            let nds = lines.saturating_sub(ds) as u16;
            let (held, qc) = if hold0.is_some() {
                if fp.did_hold { (cur0, 1u8) } else { (hold0, 1u8) }
            } else if fp.did_hold {
                (cur0, 2u8)
            } else {
                (None, 1u8)
            };
            let sc = fast_bitboard_eval(&b, rem, nds, w);
            beam.push(BeamNode { board: b, held, qc, rem_g: rem, nds, first_root: ri as u16, score: sc });
        }
        if beam.is_empty() {
            return self.reconstruct_inputs(snap, root_places[0]);
        }
        beam.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
        beam.truncate(beam_w);

        let mut next: Vec<BeamNode> = Vec::with_capacity(beam_w * 32);
        let mut best_done_root: Option<u16> = None;
        for _step in 1..q_len {
            next.clear();
            for node in &beam {
                let qc = node.qc as usize;
                let c_nh = vis_q.get(qc).copied();
                let c_h = if node.held.is_some() { node.held } else { vis_q.get(qc + 1).copied() };
                if c_nh.is_none() && c_h.is_none() {
                    continue;
                }
                self.pgen.generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);
                for &fp in &self.tmp_places {
                    let mut b = node.board;
                    let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                    let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
                    if b.rows >= 20 {
                        continue;
                    }
                    let rem = node.rem_g.saturating_sub(ds as u16);
                    if rem == 0 {
                        best_done_root = Some(node.first_root);
                        break;
                    }
                    let nds = node.nds + lines.saturating_sub(ds) as u16;
                    let (held, nqc) = if node.held.is_some() {
                        if fp.did_hold { (c_nh, (qc + 1) as u8) } else { (node.held, (qc + 1) as u8) }
                    } else if fp.did_hold {
                        (c_nh, (qc + 2) as u8)
                    } else {
                        (None, (qc + 1) as u8)
                    };
                    let sc = fast_bitboard_eval(&b, rem, nds, w);
                    next.push(BeamNode { board: b, held, qc: nqc, rem_g: rem, nds, first_root: node.first_root, score: sc });
                }
                if best_done_root.is_some() {
                    break;
                }
            }
            if let Some(ri) = best_done_root {
                return self.reconstruct_inputs(snap, root_places[ri as usize]);
            }
            if next.is_empty() {
                break;
            }
            next.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
            next.truncate(beam_w);
            std::mem::swap(&mut beam, &mut next);
        }
        let best_ri = beam[0].first_root as usize;
        self.reconstruct_inputs(snap, root_places[best_ri])
    }

    /// Hybrid Turbo-Bitboard H=8 PIMC:
    /// - Uses 30ns bitboard eval inside each world's H-ply beam (50x faster than beam.rs!)
    /// - Re-scores top `leaf_k` final leaves per world with FULL BC-4 MLP (or pure bitboard if `bc4.is_none()`)
    /// - Supports positive (risk-averse), zero (mean), negative (best-quartile), and -101 (min-world) CVaR!
    fn search_turbo_pimc(
        &mut self,
        snap: &Snapshot,
        g_rows: u16,
        rem_g0: u16,
        bag_mask0: u8,
        w_bb: &[f32; N_FEAT],
        bc4: Option<&SpatialValueModel>,
        worlds: usize,
        horizon: usize,
        beam_w: usize,
        top_roots: usize,
        leaf_k: usize,
        cvar_pct: i64,
        nds_leaf_pen: f32,
        move_seed: u64,
    ) -> Vec<Input> {
        let root_board = FastBoard::from_basic_matrix(&snap.matrix, g_rows);
        let hold0 = snap.hold.map(|c| color_to_idx(c) as u8);
        let vis_q: Vec<u8> = snap.queue.iter().take(6).map(|&c| color_to_idx(c) as u8).collect();
        if let Some(fp) = self.solve_endgame(&root_board, hold0, &vis_q, rem_g0) {
            return self.reconstruct_inputs(snap, fp);
        }
        let cur0 = vis_q.first().copied();
        let c_h0 = if hold0.is_some() { hold0 } else { vis_q.get(1).copied() };
        let mut root_places = Vec::new();
        self.pgen.generate_for_state(&self.fst, &root_board, cur0, c_h0, &mut root_places);
        if root_places.is_empty() {
            return Vec::new();
        }
        if root_places.len() == 1 {
            return self.reconstruct_inputs(snap, root_places[0]);
        }

        // Pre-rank root candidates using fast 1-ply BC-4 linear (or bitboard)
        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(root_places.len());
        let avail0 = {
            let mut m = 0u8;
            if let Some(h) = hold0 { m |= 1 << h; }
            for &p in &vis_q { m |= 1 << p; }
            m
        };
        for (ri, &fp) in root_places.iter().enumerate() {
            let mut b = root_board;
            let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
            if b.rows >= 20 {
                continue;
            }
            let rem = rem_g0.saturating_sub(ds as u16);
            if rem == 0 {
                return self.reconstruct_inputs(snap, fp);
            }
            let sc = if let Some(m) = bc4 {
                m.evaluate_board_with_bag(&b, rem, None, avail0) as f32
            } else {
                fast_bitboard_eval(&b, rem, lines.saturating_sub(ds) as u16, w_bb)
            };
            cands.push((ri, sc));
        }
        if cands.is_empty() {
            return self.reconstruct_inputs(snap, root_places[0]);
        }
        cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        cands.truncate(top_roots);

        let prev_hole0 = if g_rows > 0 {
            let em = (!root_board.data[0]) & 0x3FF;
            if em != 0 { Some(em.trailing_zeros() as u8) } else { None }
        } else {
            None
        };
        let unspawned0 = rem_g0.saturating_sub(g_rows) as usize;
        let need_q_len = (horizon + 3).max(vis_q.len());

        let mut rng = move_seed ^ 0xA5A5_161_BEEF_CAFE;
        let mut world_qs = Vec::with_capacity(worlds);
        let mut world_bags = Vec::with_capacity(worlds);
        let mut world_holes = Vec::with_capacity(worlds);
        for _ in 0..worlds {
            let (wq, wb, wh) = sample_crn_world(&vis_q, bag_mask0, prev_hole0, need_q_len, &mut rng);
            world_qs.push(wq);
            world_bags.push(wb);
            world_holes.push(wh);
        }

        let mut best_ri = cands[0].0;
        let mut best_agg = f64::INFINITY;
        let mut beam: Vec<BeamNode> = Vec::with_capacity(beam_w);
        let mut next: Vec<BeamNode> = Vec::with_capacity(beam_w * 32);

        for &(ri, _) in &cands {
            let fp0 = root_places[ri];
            let mut w_scores: Vec<f64> = Vec::with_capacity(worlds);

            for wi in 0..worlds {
                let wq = &world_qs[wi];
                let wb = &world_bags[wi];
                let wh = &world_holes[wi];

                let mut b0 = root_board;
                let o0 = &self.fst.shapes[fp0.color_idx as usize].orients[fp0.tf.2 as usize];
                let (lines0, ds0, _) = b0.place_and_sift(o0, fp0.norm_i, fp0.norm_j);
                let rem0 = rem_g0.saturating_sub(ds0 as u16);
                let nds0 = lines0.saturating_sub(ds0) as u16;
                if rem0 == 0 && b0.rows < 20 {
                    w_scores.push(-10_000.0 + 100.0);
                    continue;
                }
                if !spawn_from_stream(&mut b0, rem0, lines0, unspawned0, wh) {
                    w_scores.push(50_000.0);
                    continue;
                }
                let (held0, qc0) = if hold0.is_some() {
                    if fp0.did_hold { (cur0, 1u8) } else { (hold0, 1u8) }
                } else if fp0.did_hold {
                    (cur0, 2u8)
                } else {
                    (None, 1u8)
                };
                beam.clear();
                beam.push(BeamNode {
                    board: b0,
                    held: held0,
                    qc: qc0,
                    rem_g: rem0,
                    nds: nds0,
                    first_root: ri as u16,
                    score: fast_bitboard_eval(&b0, rem0, nds0, w_bb),
                });

                let mut best_done = f64::INFINITY;
                for step in 1..horizon {
                    next.clear();
                    for node in &beam {
                        let qc = node.qc as usize;
                        let c_nh = wq.get(qc).copied();
                        let c_h = if node.held.is_some() { node.held } else { wq.get(qc + 1).copied() };
                        if c_nh.is_none() && c_h.is_none() {
                            continue;
                        }
                        self.pgen.generate_for_state(&self.fst, &node.board, c_nh, c_h, &mut self.tmp_places);
                        for &fp in &self.tmp_places {
                            let mut b = node.board;
                            let o = &self.fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                            let (lines, ds, _) = b.place_and_sift(o, fp.norm_i, fp.norm_j);
                            let rem = node.rem_g.saturating_sub(ds as u16);
                            let nds = node.nds + lines.saturating_sub(ds) as u16;
                            if rem == 0 && b.rows < 20 {
                                let dsc = -10_000.0 + ((step + 1) as f64) * 100.0 + (b.rows as f64) * 5.0;
                                if dsc < best_done {
                                    best_done = dsc;
                                }
                                continue;
                            }
                            if !spawn_from_stream(&mut b, rem, lines, unspawned0, wh) {
                                continue;
                            }
                            let (held, nqc) = if node.held.is_some() {
                                if fp.did_hold { (c_nh, (qc + 1) as u8) } else { (node.held, (qc + 1) as u8) }
                            } else if fp.did_hold {
                                (c_nh, (qc + 2) as u8)
                            } else {
                                (None, (qc + 1) as u8)
                            };
                            let sc = fast_bitboard_eval(&b, rem, nds, w_bb);
                            next.push(BeamNode { board: b, held, qc: nqc, rem_g: rem, nds, first_root: ri as u16, score: sc });
                        }
                    }
                    if next.is_empty() {
                        beam.clear();
                        break;
                    }
                    next.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
                    next.truncate(beam_w);
                    std::mem::swap(&mut beam, &mut next);
                }

                let w_sc = if best_done < f64::INFINITY {
                    best_done
                } else if beam.is_empty() {
                    50_000.0
                } else if let Some(m) = bc4 {
                    let mut best_leaf = f64::INFINITY;
                    for node in beam.iter().take(leaf_k) {
                        let qc = node.qc as usize;
                        let in_hand = node.held.or_else(|| wq.get(qc).copied());
                        let mut avail = 0u8;
                        if let Some(h) = node.held { avail |= 1 << h; }
                        for &p in wq.iter().skip(qc).take(2) { avail |= 1 << p; }
                        let bmask = wb.get(qc.min(wb.len() - 1)).copied().unwrap_or(0x7F);
                        avail |= bmask;
                        let v = m.evaluate_board_with_bag(&node.board, node.rem_g, in_hand, avail) as f64
                            + (node.nds as f64) * (nds_leaf_pen as f64);
                        if v < best_leaf {
                            best_leaf = v;
                        }
                    }
                    best_leaf
                } else {
                    beam[0].score as f64
                };
                w_scores.push(w_sc);
            }

            let mean_sc = w_scores.iter().sum::<f64>() / w_scores.len() as f64;
            let agg = if cvar_pct > 0 && w_scores.len() >= 4 {
                let tail_k = (w_scores.len() + 3) / 4;
                w_scores.sort_by(|a, b| b.partial_cmp(a).unwrap());
                let tail_sc = w_scores[..tail_k].iter().sum::<f64>() / tail_k as f64;
                ((100 - cvar_pct) as f64 * mean_sc + cvar_pct as f64 * tail_sc) / 100.0
            } else if cvar_pct <= -101 {
                w_scores.iter().copied().fold(f64::INFINITY, f64::min)
            } else if cvar_pct < 0 && w_scores.len() >= 4 {
                let opt = (-cvar_pct) as f64;
                let tail_k = (w_scores.len() + 3) / 4;
                w_scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let tail_sc = w_scores[..tail_k].iter().sum::<f64>() / tail_k as f64;
                ((100.0 - opt) * mean_sc + opt * tail_sc) / 100.0
            } else {
                mean_sc
            };

            if agg < best_agg {
                best_agg = agg;
                best_ri = ri;
            }
        }

        self.reconstruct_inputs(snap, root_places[best_ri])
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
    if any_g { max_g } else { 0 }
}

#[derive(Clone, Copy)]
struct GameRes {
    seed: u64,
    pieces: usize,
    nds: usize,
    topout: bool,
}

fn play_pure_bb(seed: u64, w: &[f32; N_FEAT], beam_w: usize) -> GameRes {
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = TurboSearcher::new();
    let mut ds_total = 0usize;
    let mut nds_total = 0usize;
    let mut moves = 0usize;
    while ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = match stacker.snapshot() { Some(s) => s, None => break };
        assert!(snap.queue.len() <= 6);
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let mut inputs = searcher.search_pure_bitboard(&snap, g_rows, rem_g, w, beam_w);
        if inputs.is_empty() { break; }
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        ds_total += ds;
        nds_total += lines.saturating_sub(ds);
        moves += 1;
        if moves >= 320 { break; }
    }
    GameRes { seed, pieces: moves, nds: nds_total, topout: ds_total < 100 }
}

fn play_turbo_pimc(
    seed: u64,
    w_bb: &[f32; N_FEAT],
    bc4: Option<&SpatialValueModel>,
    worlds: usize,
    horizon: usize,
    beam_w: usize,
    top_roots: usize,
    leaf_k: usize,
    cvar_pct: i64,
    nds_leaf_pen: f32,
) -> GameRes {
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut searcher = TurboSearcher::new();
    let mut bag_tracker = BagTracker::new();
    let mut ds_total = 0usize;
    let mut nds_total = 0usize;
    let mut moves = 0usize;
    while ds_total < 100 && stacker.current_piece_type().is_some() {
        let snap = match stacker.snapshot() { Some(s) => s, None => break };
        assert!(snap.queue.len() <= 6);
        let g_rows = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let bag_mask = bag_tracker.observe(snap.hold, &snap.queue);
        let move_seed = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(moves as u64);
        let mut inputs = searcher.search_turbo_pimc(
            &snap, g_rows, rem_g, bag_mask, w_bb, bc4, worlds, horizon, beam_w, top_roots, leaf_k, cvar_pct, nds_leaf_pen, move_seed,
        );
        if inputs.is_empty() { break; }
        assert_eq!(inputs.pop(), Some(Input::HD));
        stacker.run(inputs);
        let (lines, ds) = stacker.hard_drop();
        ds_total += ds;
        nds_total += lines.saturating_sub(ds);
        moves += 1;
        if moves >= 320 { break; }
    }
    GameRes { seed, pieces: moves, nds: nds_total, topout: ds_total < 100 }
}

fn run_par<F: Fn(u64) -> GameRes + Sync>(seeds: &[u64], f: F) -> (Vec<GameRes>, f64) {
    let t0 = Instant::now();
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(seeds.len().max(1));
    let chunk_sz = (seeds.len() + n_threads - 1) / n_threads;
    let res: Vec<GameRes> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds.chunks(chunk_sz).map(|sl| {
            let f_ref = &f;
            sc.spawn(move || sl.iter().map(|&s| f_ref(s)).collect::<Vec<_>>())
        }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    (res, t0.elapsed().as_secs_f64())
}

fn print_summary(tag: &str, res: &[GameRes], wall_s: f64) {
    let n = res.len();
    let top_cnt = res.iter().filter(|r| r.topout).count();
    let mut ok: Vec<usize> = res.iter().filter(|r| !r.topout).map(|r| r.pieces).collect();
    ok.sort_unstable();
    if ok.is_empty() {
        println!("{tag:<30} ALL TOPOUT ({top_cnt}/{n}) | wall={wall_s:.1}s");
        return;
    }
    let mean = ok.iter().sum::<usize>() as f64 / ok.len() as f64;
    let nds = res.iter().filter(|r| !r.topout).map(|r| r.nds).sum::<usize>() as f64 / ok.len() as f64;
    let min_p = ok[0];
    let p10 = ok[(ok.len() / 10).min(ok.len() - 1)];
    let p25 = ok[(ok.len() / 4).min(ok.len() - 1)];
    let p50 = ok[ok.len() / 2];
    let sd = (ok.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / ok.len() as f64).sqrt();
    let g_hr = (n as f64) * 3600.0 / wall_s.max(0.001);
    println!(
        "{tag:<30} ok={:2}/{n:2} top={:4.1}% mean={mean:6.2} nds={nds:5.2} | min={min_p:3} P10={p10:3} P25={p25:3} P50={p50:3} SD={sd:4.2} | wall={wall_s:5.1}s ({g_hr:6.0} g/hr)",
        ok.len(), 100.0 * top_cnt as f64 / n as f64
    );
    let seed_str: Vec<String> = res.iter().map(|r| {
        if r.topout { format!("{}:TOP", r.seed) } else { format!("{}:{}", r.seed, r.pieces) }
    }).collect();
    println!("  seeds: [{}]", seed_str.join(", "));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("pimc");
    let n_seeds: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let start_seed: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(30001);
    let seeds: Vec<u64> = (start_seed..(start_seed + n_seeds as u64)).collect();

    if mode == "evolve_bb" {
        let gens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
        let dev20: Vec<u64> = (30001..=30020).collect();
        let mut w = DEFAULT_W;
        let scales: [f32; N_FEAT] = w.map(|v| v.abs().max(5.0));
        let mut adam_m = [0.0f64; N_FEAT];
        let mut adam_v = [0.0f64; N_FEAT];
        let mut rng = 0x161_0000_BEEF_CAFEu64;

        println!("=== turbo_161 evolve_bb: Pure 30ns Bitboard (ZERO BC-4!) Legal p=5 ES ===");
        let (r0, t0) = run_par(&dev20, |s| play_pure_bb(s, &w, 24));
        print_summary("Gen 0 PRIOR dev20@b24", &r0, t0);
        let mut best_w = w;
        let mut best_mean = r0.iter().map(|r| if r.topout { 240.0 } else { r.pieces as f64 }).sum::<f64>() / dev20.len() as f64;

        let pairs = 8usize;
        let batch = 16usize;
        let sigma = 0.18f32;
        let lr = 0.08f64;

        for g in 1..=gens {
            let tg = Instant::now();
            let s0 = 50001 + ((g as u64 - 1) * batch as u64) % 9000;
            let tr: Vec<u64> = (s0..(s0 + batch as u64)).collect();
            let mut eps_all = Vec::with_capacity(pairs);
            let mut diffs = Vec::with_capacity(pairs);
            for _ in 0..pairs {
                let mut eps = [0.0f32; N_FEAT];
                let mut wp = [0.0f32; N_FEAT];
                let mut wn = [0.0f32; N_FEAT];
                for i in 0..N_FEAT {
                    eps[i] = next_normal(&mut rng);
                    let d = sigma * scales[i] * eps[i];
                    wp[i] = w[i] + d;
                    wn[i] = w[i] - d;
                }
                let (rp, _) = run_par(&tr, |s| play_pure_bb(s, &wp, 20));
                let (rn, _) = run_par(&tr, |s| play_pure_bb(s, &wn, 20));
                let lp = rp.iter().map(|r| if r.topout { 230.0 } else { r.pieces as f64 }).sum::<f64>() / tr.len() as f64;
                let ln = rn.iter().map(|r| if r.topout { 230.0 } else { r.pieces as f64 }).sum::<f64>() / tr.len() as f64;
                diffs.push(ln - lp);
                eps_all.push(eps);
            }
            let rms = (diffs.iter().map(|d| d * d).sum::<f64>() / pairs as f64).sqrt().max(1e-6);
            let mut grad = [0.0f64; N_FEAT];
            for p in 0..pairs {
                let wt = diffs[p] / rms;
                for i in 0..N_FEAT {
                    grad[i] += wt * (eps_all[p][i] as f64);
                }
            }
            for i in 0..N_FEAT {
                let gi = grad[i] / pairs as f64;
                adam_m[i] = 0.8 * adam_m[i] + 0.2 * gi;
                adam_v[i] = 0.99 * adam_v[i] + 0.01 * gi * gi;
                let mh = adam_m[i] / (1.0 - 0.8f64.powi(g as i32));
                let vh = adam_v[i] / (1.0 - 0.99f64.powi(g as i32));
                w[i] += (lr * mh / (vh.sqrt() + 1e-8)) as f32 * scales[i];
            }
            if g % 5 == 0 || g == gens {
                let (rv, tv) = run_par(&dev20, |s| play_pure_bb(s, &w, 24));
                print_summary(&format!("Gen {g:2} CAND dev20@b24"), &rv, tv);
                let mv = rv.iter().map(|r| if r.topout { 240.0 } else { r.pieces as f64 }).sum::<f64>() / dev20.len() as f64;
                if mv < best_mean {
                    best_mean = mv;
                    best_w = w;
                    println!("  >>> NEW BEST pure-BB mean={best_mean:.2}! w={best_w:?}");
                }
            } else {
                println!("Gen {g:2}/{gens} | rms_diff={rms:.2} | wall={:.1}s", tg.elapsed().as_secs_f64());
            }
        }
        println!("FINAL BEST W = {best_w:?}");
        return;
    }

    if mode == "pimc" {
        let mut sm = SpatialValueModel::load_from_file("models/spatial_bc4.txt").expect("load bc4");
        sm.prepare_fast();
        let bc4 = Arc::new(sm);

        println!("=== turbo_161 Hybrid Turbo-Bitboard H=8 PIMC (seeds {start_seed}..={}, n={n_seeds}) ===", start_seed + n_seeds as u64 - 1);
        for &(name, cvar, nds_p, h) in &[
            ("1_TurboPIMC_h8_cvar+25", 25i64, 0.0f32, 8usize),
            ("2_TurboPIMC_h8_cvar0", 0, 0.0, 8),
            ("3_TurboPIMC_h8_cvar-50", -50, 0.0, 8),
            ("4_TurboPIMC_h8_cvar-100", -100, 0.0, 8),
            ("5_TurboPIMC_h8_minworld", -101, 0.0, 8),
        ] {
            let bc4_ref = bc4.as_ref();
            let (res, wall) = run_par(&seeds, |s| {
                play_turbo_pimc(s, &DEFAULT_W, Some(bc4_ref), 8, h, 10, 8, 3, cvar, nds_p)
            });
            print_summary(name, &res, wall);
        }
    }
}
