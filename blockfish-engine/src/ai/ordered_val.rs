//! Lightweight Ordered `Next 5` Value Residual (`OrderedValueResidual`) added on top of frozen BC-4.
//!
//! Design:
//! - Input (`INPUT_DIM = 96` floats): board height/diff contour (19), top garbage hole one-hot + cover (11),
//!   board/garbage summary (6), Hold one-hot (8), ordered `vis_q[0..6]` slot-indexed one-hot (48),
//!   and order-aware summary flags (4).
//! - Architecture: compact 2-layer MLP (`96 -> 48 (ReLU) -> 1`) with zero-initialized output head
//!   so initial residual is identically `0.0 cp` (`V_total == V_bc4`).
//! - Strict Legal `p=5`: reads ONLY `vis_q[..vis_len]` (never peeks beyond observable preview).

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

use super::fast::FastBoard;

pub const ORD_INPUT_DIM: usize = 96;
pub const ORD_HIDDEN_DIM: usize = 48;

#[derive(Clone, Debug)]
pub struct OrderedValueResidual {
    /// Hidden layer weights `[ORD_HIDDEN_DIM * ORD_INPUT_DIM]` (row-major: `h * ORD_INPUT_DIM + i`).
    pub w1: Vec<f32>,
    /// Hidden layer biases `[ORD_HIDDEN_DIM]`.
    pub b1: Vec<f32>,
    /// Output layer weights `[ORD_HIDDEN_DIM]` (in centipieces).
    pub w2: Vec<f32>,
    /// Output scalar bias (in centipieces).
    pub b2: f32,
    /// Clamp bound on residual magnitude in centipieces (default `300.0`).
    pub max_abs_cp: f32,
    /// If true, encodes `vis_q` as strictly unordered piece counts (Queue-Blind Placebo control
    /// with identical `96 -> 48 -> 1` parameter count and board/hold/vis_len features).
    pub queue_blind: bool,
    /// Minimum `vis_q.len()` required to apply residual (`0` = always apply; e.g. `2` = skip `vis_len < 2`).
    pub min_vis_len: usize,
}

impl OrderedValueResidual {
    /// Initialize with deterministic small He-like hidden weights and ZERO output head (`delta_v == 0.0`).
    pub fn new_zero_head(seed: u64) -> Self {
        let mut rng = seed ^ 0x9E3779B97F4A7C15;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545F4914F6CDD1D)
        };
        let scale = (2.0f32 / ORD_INPUT_DIM as f32).sqrt() * 0.5;
        let mut w1 = vec![0.0f32; ORD_HIDDEN_DIM * ORD_INPUT_DIM];
        for v in &mut w1 {
            let u = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            *v = u * scale;
        }
        Self {
            w1,
            b1: vec![0.0f32; ORD_HIDDEN_DIM],
            w2: vec![0.0f32; ORD_HIDDEN_DIM],
            b2: 0.0,
            max_abs_cp: 300.0,
            queue_blind: false,
            min_vis_len: 0,
        }
    }

    /// Extract the 96-dim legal feature vector strictly from observable `(board, rem_g, hold, vis_q)`.
    #[inline]
    pub fn extract_features(
        board: &FastBoard,
        rem_g: u16,
        hold: Option<u8>,
        vis_q: &[u8],
        out: &mut [f32; ORD_INPUT_DIM],
    ) {
        Self::extract_features_ex(board, rem_g, hold, vis_q, false, out);
    }

    /// Extract features with explicit `queue_blind` flag (unordered piece counts when true).
    #[inline]
    pub fn extract_features_ex(
        board: &FastBoard,
        rem_g: u16,
        hold: Option<u8>,
        vis_q: &[u8],
        queue_blind: bool,
        out: &mut [f32; ORD_INPUT_DIM],
    ) {
        *out = [0.0f32; ORD_INPUT_DIM];
        let col_h = board.col_heights();
        let mut max_h = 0u8;
        let mut center_max_h = 0u8;
        for c in 0..10 {
            let h = col_h[c];
            out[c] = (h as f32) / 20.0;
            if h > max_h {
                max_h = h;
            }
            if (3..=6).contains(&c) && h > center_max_h {
                center_max_h = h;
            }
        }
        // 10..19: surface diffs
        for c in 0..9 {
            out[10 + c] = ((col_h[c + 1] as f32) - (col_h[c] as f32)) / 10.0;
        }
        // 19..30: top garbage hole one-hot (10) + blocks over top hole (1)
        let mut h0_col: Option<usize> = None;
        let mut h0_cover = 0usize;
        if board.garbage_rows > 0 && board.rows > 0 {
            let top_g = (board.garbage_rows as usize).min(board.rows as usize) - 1;
            let row = board.data[top_g];
            if let Some(hc) = (0..10usize).find(|&c| (row & (1u16 << c)) == 0) {
                h0_col = Some(hc);
                out[19 + hc] = 1.0;
                for r in (top_g + 1)..(board.rows as usize) {
                    if (board.data[r] & (1u16 << hc)) != 0 {
                        h0_cover += 1;
                    }
                }
            }
        }
        out[29] = (h0_cover as f32).min(12.0) / 10.0;

        // 30..36: 2nd garbage hole delta / board & garbage summary
        let mut h1_same_side = 0.0f32;
        if board.garbage_rows >= 2 && board.rows >= 2 {
            let r1 = (board.garbage_rows as usize).min(board.rows as usize) - 2;
            let row1 = board.data[r1];
            if let (Some(c0), Some(c1)) = (
                h0_col,
                (0..10usize).find(|&c| (row1 & (1u16 << c)) == 0),
            ) {
                h1_same_side = ((c1 as f32) - (c0 as f32)) / 9.0;
            }
        }
        // Count covered holes above garbage
        let mut holes = 0usize;
        let g_r = board.garbage_rows as usize;
        for c in 0..10usize {
            let ch = col_h[c] as usize;
            let bit = 1u16 << c;
            for r in g_r..ch {
                if (board.data[r] & bit) == 0 {
                    holes += 1;
                }
            }
        }
        out[30] = h1_same_side;
        out[31] = (board.garbage_rows as f32) / 10.0;
        out[32] = (rem_g as f32) / 100.0;
        out[33] = (max_h as f32) / 20.0;
        out[34] = (center_max_h as f32) / 20.0;
        out[35] = (holes as f32).min(25.0) / 20.0;

        // 36..44: hold one-hot (0..6 = piece, 7 = None)
        let h_slot = match hold {
            Some(p) if (p as usize) < 7 => p as usize,
            _ => 7,
        };
        out[36 + h_slot] = 1.0;

        // 44..92: ordered vis_q[0..6] slot-indexed one-hot OR unordered counts when queue_blind
        let vlen = vis_q.len().min(6);
        let mut has_i_2 = 0.0f32;
        let mut has_i_4 = 0.0f32;
        if queue_blind {
            let mut cnts = [0u8; 7];
            for &pc in &vis_q[..vlen] {
                cnts[(pc as usize).min(6)] += 1;
            }
            for p in 0..7 {
                out[44 + p] = (cnts[p] as f32) / 2.0;
            }
            let has_i = if cnts[0] > 0 { 1.0 } else { 0.0 };
            has_i_2 = has_i;
            has_i_4 = has_i;
        } else {
            for slot in 0..6 {
                let base = 44 + slot * 8;
                if slot < vlen {
                    let p = (vis_q[slot] as usize).min(6);
                    out[base + p] = 1.0;
                    // Color::I -> idx 0 in fast.rs (I=0, O=1, T=2, S=3, Z=4, J=5, L=6)
                    if p == 0 {
                        if slot < 2 {
                            has_i_2 = 1.0;
                        }
                        if slot < 4 {
                            has_i_4 = 1.0;
                        }
                    }
                } else {
                    out[base + 7] = 1.0;
                }
            }
        }

        // 92..96: order-aware (or unordered when queue_blind) summary flags
        out[92] = (vlen as f32) / 6.0;
        out[93] = has_i_2;
        out[94] = has_i_4;
        out[95] = if max_h >= 15 || center_max_h >= 14 {
            1.0
        } else {
            0.0
        };
    }

    /// Forward pass returning unclamped raw residual in centipieces and hidden activations.
    #[inline]
    pub fn forward_raw(&self, x: &[f32; ORD_INPUT_DIM]) -> (f32, [f32; ORD_HIDDEN_DIM]) {
        let mut h = [0.0f32; ORD_HIDDEN_DIM];
        let mut out = self.b2;
        for j in 0..ORD_HIDDEN_DIM {
            let row = &self.w1[j * ORD_INPUT_DIM..(j + 1) * ORD_INPUT_DIM];
            let mut sum = self.b1[j];
            for i in 0..ORD_INPUT_DIM {
                sum += row[i] * x[i];
            }
            let act = if sum > 0.0 { sum } else { 0.0 };
            h[j] = act;
            out += self.w2[j] * act;
        }
        (out, h)
    }

    /// Evaluate clamped residual in centipieces for a given legal observable state.
    /// Enforces safety floor: when `max_h >= 18`, residual cannot be negative (never discounts topout risk).
    #[inline]
    pub fn evaluate_cp(
        &self,
        board: &FastBoard,
        rem_g: u16,
        hold: Option<u8>,
        vis_q: &[u8],
    ) -> f64 {
        if rem_g == 0 || board.rows >= 20 || vis_q.len() < self.min_vis_len {
            return 0.0;
        }
        let mut x = [0.0f32; ORD_INPUT_DIM];
        Self::extract_features_ex(board, rem_g, hold, vis_q, self.queue_blind, &mut x);
        let (raw, _) = self.forward_raw(&x);
        let mut v = raw.clamp(-self.max_abs_cp, self.max_abs_cp);
        if board.rows >= 18 && v < 0.0 {
            v = 0.0;
        }
        v as f64
    }

    /// Accumulate analytical gradients `(d_loss / d_out)` into gradient buffers.
    #[inline]
    pub fn backward_accum(
        &self,
        x: &[f32; ORD_INPUT_DIM],
        h: &[f32; ORD_HIDDEN_DIM],
        d_out: f32,
        gw1: &mut [f32],
        gb1: &mut [f32],
        gw2: &mut [f32],
        gb2: &mut f32,
    ) {
        *gb2 += d_out;
        for j in 0..ORD_HIDDEN_DIM {
            let hj = h[j];
            gw2[j] += d_out * hj;
            if hj > 0.0 {
                let dh = d_out * self.w2[j];
                gb1[j] += dh;
                let base = j * ORD_INPUT_DIM;
                for i in 0..ORD_INPUT_DIM {
                    let xi = x[i];
                    if xi != 0.0 {
                        gw1[base + i] += dh * xi;
                    }
                }
            }
        }
    }

    pub fn save_to_file(&self, path: &str) -> std::io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        writeln!(
            w,
            "ORD_VAL_V1 {} {} {} {} {}",
            ORD_INPUT_DIM,
            ORD_HIDDEN_DIM,
            self.max_abs_cp,
            if self.queue_blind { 1 } else { 0 },
            self.min_vis_len
        )?;
        writeln!(w, "{}", self.b2)?;
        for (i, &v) in self.b1.iter().enumerate() {
            if i > 0 { write!(w, " ")?; }
            write!(w, "{}", v)?;
        }
        writeln!(w)?;
        for (i, &v) in self.w2.iter().enumerate() {
            if i > 0 { write!(w, " ")?; }
            write!(w, "{}", v)?;
        }
        writeln!(w)?;
        for j in 0..ORD_HIDDEN_DIM {
            let base = j * ORD_INPUT_DIM;
            for i in 0..ORD_INPUT_DIM {
                if i > 0 { write!(w, " ")?; }
                write!(w, "{}", self.w1[base + i])?;
            }
            writeln!(w)?;
        }
        Ok(())
    }

    pub fn load_from_file(path: &str) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let mut lines = BufReader::new(f).lines();
        let hdr = lines.next().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "empty file")
        })??;
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        if parts.len() < 4 || parts[0] != "ORD_VAL_V1" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad header",
            ));
        }
        let max_abs_cp: f32 = parts[3].parse().map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "bad max_abs_cp")
        })?;
        let queue_blind = parts.get(4).map_or(false, |s| *s == "1");
        let min_vis_len = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
        let b2: f32 = lines.next().unwrap()?.trim().parse().unwrap();
        let b1: Vec<f32> = lines
            .next()
            .unwrap()?
            .split_whitespace()
            .map(|s| s.parse::<f32>().unwrap())
            .collect();
        let w2: Vec<f32> = lines
            .next()
            .unwrap()?
            .split_whitespace()
            .map(|s| s.parse::<f32>().unwrap())
            .collect();
        let mut w1 = Vec::with_capacity(ORD_HIDDEN_DIM * ORD_INPUT_DIM);
        for _ in 0..ORD_HIDDEN_DIM {
            let row: Vec<f32> = lines
                .next()
                .unwrap()?
                .split_whitespace()
                .map(|s| s.parse::<f32>().unwrap())
                .collect();
            w1.extend(row);
        }
        Ok(Self {
            w1,
            b1,
            w2,
            b2,
            max_abs_cp,
            queue_blind,
            min_vis_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BasicMatrix;

    #[test]
    fn test_ordered_val_zero_init_sequence_sensitivity_and_grad() {
        let mut mat = BasicMatrix::with_cols(10);
        for r in 0..4u16 {
            for c in 0..10u16 {
                if c != (r * 2) % 10 {
                    mat.set((r, c));
                }
            }
        }
        let fb = FastBoard::from_basic_matrix(&mat, 4);

        // 1. Zero-initialized head produces exact 0.0 cp
        let mut m = OrderedValueResidual::new_zero_head(42);
        let q1 = [0u8, 1, 2, 3, 4, 5];
        let q2 = [0u8, 5, 4, 3, 2, 1];
        assert_eq!(m.evaluate_cp(&fb, 50, Some(6), &q1), 0.0);
        assert_eq!(m.evaluate_cp(&fb, 50, Some(6), &q2), 0.0);

        // 2. Nonzero head is strictly sensitive to Next-5 ordering when queue_blind == false
        for (j, w) in m.w2.iter_mut().enumerate() {
            *w = if j % 2 == 0 { 15.0 } else { -12.0 };
        }
        let v1 = m.evaluate_cp(&fb, 50, Some(6), &q1);
        let v2 = m.evaluate_cp(&fb, 50, Some(6), &q2);
        assert!(
            (v1 - v2).abs() > 1e-3,
            "OrderedValueResidual must distinguish Next-5 permutations: v1={} v2={}",
            v1,
            v2
        );

        // 2b. Queue-Blind Placebo is 100% invariant to any permutation of vis_q
        let mut m_qb = m.clone();
        m_qb.queue_blind = true;
        let vb1 = m_qb.evaluate_cp(&fb, 50, Some(6), &q1);
        let vb2 = m_qb.evaluate_cp(&fb, 50, Some(6), &q2);
        assert!(
            (vb1 - vb2).abs() < 1e-9,
            "Queue-Blind Placebo must be invariant to vis_q permutations: vb1={} vb2={}",
            vb1,
            vb2
        );

        // 3. Zero peeking beyond vis_q[..6]
        let q1_ext = [0u8, 1, 2, 3, 4, 5, 6, 6];
        assert_eq!(
            m.evaluate_cp(&fb, 50, Some(6), &q1),
            m.evaluate_cp(&fb, 50, Some(6), &q1_ext)
        );

        // 4. Finite-difference gradient check
        let mut x = [0.0f32; ORD_INPUT_DIM];
        OrderedValueResidual::extract_features(&fb, 50, Some(6), &q1, &mut x);
        let (y0, h0) = m.forward_raw(&x);
        let mut gw1 = vec![0.0f32; m.w1.len()];
        let mut gb1 = vec![0.0f32; m.b1.len()];
        let mut gw2 = vec![0.0f32; m.w2.len()];
        let mut gb2 = 0.0f32;
        m.backward_accum(&x, &h0, 1.0, &mut gw1, &mut gb1, &mut gw2, &mut gb2);
        let eps = 1e-3f32;
        for &idx in &[0usize, 7, 23] {
            let orig = m.w2[idx];
            m.w2[idx] = orig + eps;
            let yp = m.forward_raw(&x).0;
            m.w2[idx] = orig - eps;
            let ym = m.forward_raw(&x).0;
            m.w2[idx] = orig;
            let fd = (yp - ym) / (2.0 * eps);
            assert!((fd - gw2[idx]).abs() < 1e-2, "w2[{}]: fd={} ana={}", idx, fd, gw2[idx]);
        }
        assert!((y0 - m.forward_raw(&x).0).abs() < 1e-6);
    }
}
