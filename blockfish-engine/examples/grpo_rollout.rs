//! Ultra-fast multi-threaded 100% Legal p=5 ResNet rollout & GRPO trajectory collector.
//!
//! Connects concurrent worker threads to `scripts/resnet_eval_server.py` (micro-batched GPU),
//! uses exact pre-spawn `BFDS0001` 44-byte packing, and supports:
//! - Greedy (`--temp 0.0`) evaluation of 1-ply ResNet (pure or BC-4 convex blended)
//! - Paired-seed stochastic rollouts (`--group-size G --temp T`) for GRPO / AWR RL
//! - Compact binary trajectory export (`--dump-bin <path>`, format `BFGR0001`)

use block_stacker::{Config as BSConfig, Ruleset, Stacker};
use blockfish::{
    ai::{
        fast::{color_to_idx, FastBoard, FastPlaceGen, FastShapeTable},
        spatial_val::SpatialValueModel,
        BagTracker, BeamConfig, FastAI,
    },
    StackerExt as _,
};
use std::convert::TryInto;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::Instant;

const MOVE_BYTES: usize = 44;

struct ResNetClient {
    stream: UnixStream,
    req_buf: Vec<u8>,
    resp_buf: Vec<u8>,
}

impl ResNetClient {
    fn connect(sock_path: &str) -> Self {
        let stream = UnixStream::connect(sock_path)
            .unwrap_or_else(|e| panic!("Failed to connect to {}: {}", sock_path, e));
        Self {
            stream,
            req_buf: Vec::with_capacity(1 << 16),
            resp_buf: Vec::with_capacity(1 << 14),
        }
    }

    /// Evaluate N packed 44-byte MoveRecs on GPU; returns Vec<(logit, val)>.
    fn eval_batch(&mut self, packed: &[u8]) -> Vec<(f32, f32)> {
        let n = packed.len() / MOVE_BYTES;
        if n == 0 {
            return Vec::new();
        }
        self.req_buf.clear();
        self.req_buf.extend_from_slice(&(n as u32).to_le_bytes());
        self.req_buf.extend_from_slice(packed);
        self.stream
            .write_all(&self.req_buf)
            .expect("socket write failed");

        self.resp_buf.resize(n * 8, 0);
        self.stream
            .read_exact(&mut self.resp_buf)
            .expect("socket read failed");

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let off = i * 8;
            let logit = f32::from_le_bytes(self.resp_buf[off..off + 4].try_into().unwrap());
            let val = f32::from_le_bytes(self.resp_buf[off + 4..off + 8].try_into().unwrap());
            out.push((logit, val));
        }
        out
    }
}

#[inline]
fn pack_move_rec(
    out: &mut Vec<u8>,
    b: &FastBoard,
    rem_g: u16,
    held: Option<u8>,
    next5: [u8; 5],
    bag_mask: u8,
    lines: u8,
    ds_d: u8,
) {
    let mut rec = [0u8; MOVE_BYTES];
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

#[inline]
fn avail_mask_from_vis(held: Option<u8>, rem_vis: &[u8], bag_mask: u8) -> u8 {
    let mut m = 0u8;
    if let Some(h) = held {
        if h < 7 {
            m |= 1u8 << h;
        }
    }
    for &p in rem_vis.iter().take(5) {
        if p < 7 {
            m |= 1u8 << p;
        }
    }
    if rem_vis.len() < 5 {
        m |= bag_mask & 0x7F;
    }
    m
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

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_f64(rng: &mut u64) -> f64 {
    (splitmix64(rng) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

/// Deterministic CRN cheese spawner used between internal lookahead plies (d >= 1).
/// Never peeks at real future game RNG; uses a local step-seeded PRNG shared across all
/// root candidates at the same ply so comparisons are common-random-number (CRN) fair.
fn spawn_crn_cheese(b: &mut FastBoard, rem_g: u16, lines_cleared: u8, rng: &mut u64) -> bool {
    let target_g: usize = if lines_cleared > 0 { 4 } else { 9 };
    let g = b.garbage_rows as usize;
    let unspawned = (rem_g as usize).saturating_sub(g);
    let num = target_g.saturating_sub(g).min(unspawned);
    if num == 0 {
        return b.rows < 20;
    }
    let old_rows = b.rows as usize;
    if old_rows + num >= 20 {
        return false;
    }
    let mut prev_hole: usize = if g > 0 {
        let m = (!b.data[0]) & 0x3FF;
        if m != 0 {
            m.trailing_zeros() as usize
        } else {
            10
        }
    } else {
        10
    };
    for r in (0..old_rows).rev() {
        b.data[r + num] = b.data[r];
    }
    for k in 0..num {
        let r = splitmix64(rng);
        let hole = if prev_hole < 10 {
            let mut h = ((r >> 33) as usize) % 9;
            if h >= prev_hole {
                h += 1;
            }
            h
        } else {
            ((r >> 33) as usize) % 10
        };
        b.data[num - 1 - k] = 0x3FF & !(1u16 << hole);
        prev_hole = hole;
    }
    b.rows = (old_rows + num) as u8;
    b.garbage_rows = (g + num) as u8;
    true
}

#[derive(Clone, Copy)]
struct LookNode {
    board: FastBoard,
    held: Option<u8>,
    q_start: u8,
    rem_g: u16,
    root_idx: u8,
    score: f32,
    won: bool,
}

struct RecordedDec {
    step: u16,
    nds_so_far: u16,
    n_moves: u8,
    chosen_idx: u8,
    moves_raw: Vec<u8>,
}

struct GameResult {
    seed: u64,
    group_id: usize,
    pcs: usize,
    nds: usize,
    ds_total: usize,
    #[allow(dead_code)]
    zero_ds: usize,
    topout: bool,
    top_reason: &'static str,
    decs: Vec<RecordedDec>,
}

fn play_one_game(
    seed: u64,
    group_id: usize,
    client: &mut ResNetClient,
    fst: &FastShapeTable,
    bc4: Option<&SpatialValueModel>,
    alpha: f32,
    temp: f32,
    depth: usize,
    beam_w: usize,
    top_roots: usize,
    record: bool,
    debug_steps: usize,
) -> GameResult {
    let mut game_cfg = BSConfig::default();
    game_cfg.garbage.total_lines = Some(100);
    game_cfg.prng_seed = Some(seed);
    let mut stacker = Stacker::new(Ruleset::guideline().into(), game_cfg);
    let mut ai = FastAI::new(BeamConfig::default());
    let mut tracker = BagTracker::new();
    let mut pgen = FastPlaceGen::new();
    let mut tmp_places = Vec::with_capacity(64);
    let mut packed = Vec::with_capacity(64 * MOVE_BYTES);
    let mut scores = Vec::with_capacity(64);
    let mut over20 = Vec::with_capacity(64);
    let mut root_states: Vec<(FastBoard, Option<u8>, u8, u16, u8)> = Vec::with_capacity(64);
    let mut decs = if record {
        Vec::with_capacity(220)
    } else {
        Vec::new()
    };

    let mut rng = seed
        .wrapping_mul(0x9E3779B97F4A7C15)
        .wrapping_add((group_id as u64).wrapping_mul(0xBF58476D1CE4E5B9))
        .wrapping_add(1337);

    let mut ds_total = 0usize;
    let mut pieces = 0usize;
    let mut nds = 0usize;
    let mut zero_ds = 0usize;
    let mut topout = false;
    let mut top_reason: &'static str = "ok";

    while ds_total < 100 && pieces < 350 && stacker.current_piece_type().is_some() {
        let snap = match stacker.snapshot() {
            Some(s) => s,
            None => {
                topout = true;
                top_reason = "no_snap";
                break;
            }
        };
        let bag_mask = tracker.observe(snap.hold, &snap.queue);
        let g = garbage_rows(&stacker);
        let rem_g = 100usize.saturating_sub(ds_total) as u16;
        let b0 = FastBoard::from_basic_matrix(&snap.matrix, g);

        let vis_q: Vec<u8> = snap.queue.iter().map(|&c| color_to_idx(c) as u8).collect();
        let cur_held: Option<u8> = snap.hold.map(|c| color_to_idx(c) as u8);
        let cur0 = vis_q.first().copied();
        let (c_nh, c_h) = if cur_held.is_some() {
            (cur0, cur_held)
        } else {
            (cur0, vis_q.get(1).copied())
        };

        pgen.generate_for_state(fst, &b0, c_nh, c_h, &mut tmp_places);
        if tmp_places.is_empty() {
            topout = true;
            top_reason = "no_places";
            break;
        }

        // Pack all legal candidate placements (exact pre-spawn BFDS0001 format)
        packed.clear();
        over20.clear();
        root_states.clear();
        let mut win_idx: Option<usize> = None;
        let mut bc4_vals: Vec<f32> = Vec::new();
        if bc4.is_some() && alpha < 1.0 {
            bc4_vals.reserve(tmp_places.len());
        }

        for (idx, &fp) in tmp_places.iter().enumerate() {
            let mut b2 = b0;
            let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
            let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
            let rem2 = rem_g.saturating_sub(ds2 as u16);
            over20.push(b2.rows >= 20);
            if rem2 == 0 && b2.rows < 20 && win_idx.is_none() {
                win_idx = Some(idx);
            }
            let (held2, q_start) = if cur_held.is_some() {
                if fp.did_hold {
                    (cur0, 1usize)
                } else {
                    (cur_held, 1usize)
                }
            } else if fp.did_hold {
                (cur0, 2usize)
            } else {
                (None, 1usize)
            };
            if depth > 1 {
                root_states.push((b2, held2, q_start as u8, rem2, l2));
            }
            let mut next5 = [7u8; 5];
            for k in 0..5 {
                if q_start + k < vis_q.len() {
                    next5[k] = vis_q[q_start + k];
                }
            }
            pack_move_rec(&mut packed, &b2, rem2, held2, next5, bag_mask, l2, ds2);
            if let Some(sm) = bc4 {
                if alpha < 1.0 {
                    let rem_vis = if q_start < vis_q.len() {
                        &vis_q[q_start..]
                    } else {
                        &[]
                    };
                    let in_hand2 = held2.or_else(|| rem_vis.first().copied());
                    let avail2 = avail_mask_from_vis(held2, rem_vis, bag_mask);
                    let bv = (sm.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2) as f32
                        * 0.01)
                        .clamp(-50.0, 500.0);
                    bc4_vals.push(bv);
                }
            }
        }

        let chosen_idx = if let Some(wi) = win_idx {
            wi
        } else {
            let evals = client.eval_batch(&packed);
            scores.clear();
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let mut n_nan = 0usize;
            for (i, &(_logit, val)) in evals.iter().enumerate() {
                if !val.is_finite() {
                    n_nan += 1;
                } else {
                    if val < min_v {
                        min_v = val;
                    }
                    if val > max_v {
                        max_v = val;
                    }
                }
                let mut s = if alpha < 1.0 && !bc4_vals.is_empty() {
                    (1.0 - alpha) * bc4_vals[i] + alpha * val
                } else {
                    val
                };
                if over20[i] {
                    s += 1000.0;
                }
                scores.push(s);
            }

            // Optional fast visible-queue multi-ply lockstep beam (100% legal p=5, 1 GPU call/ply)
            if depth > 1 && !scores.is_empty() {
                let mut root_order: Vec<usize> = (0..scores.len()).collect();
                root_order.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]));
                let kr = top_roots.min(root_order.len());
                let kept_roots = &root_order[..kr];

                // Build initial frontier after ply-0 CRN cheese spawn
                let ply0_seed = splitmix64(&mut rng);
                let mut frontier: Vec<LookNode> = Vec::with_capacity(kr * beam_w);
                for (ri_slot, &orig_idx) in kept_roots.iter().enumerate() {
                    let (mut b, h, qs, rg, l2) = root_states[orig_idx];
                    let mut r_loc = ply0_seed;
                    if spawn_crn_cheese(&mut b, rg, l2, &mut r_loc) {
                        frontier.push(LookNode {
                            board: b,
                            held: h,
                            q_start: qs,
                            rem_g: rg,
                            root_idx: ri_slot as u8,
                            score: scores[orig_idx],
                            won: false,
                        });
                    }
                }

                let mut root_best = vec![1e6f32; kr];
                let mut child_places = Vec::with_capacity(64);
                let mut child_packed = Vec::with_capacity(kr * beam_w * 48 * MOVE_BYTES);
                let mut child_bc4: Vec<f32> = Vec::new();
                let mut child_meta: Vec<(LookNode, u8)> = Vec::with_capacity(kr * beam_w * 48);

                for d in 1..depth {
                    if frontier.is_empty() {
                        break;
                    }
                    child_packed.clear();
                    child_bc4.clear();
                    child_meta.clear();

                    for node in &frontier {
                        if node.won {
                            root_best[node.root_idx as usize] =
                                root_best[node.root_idx as usize].min(node.score);
                            continue;
                        }
                        let qs = node.q_start as usize;
                        let c0 = vis_q.get(qs).copied();
                        let (c_nh2, c_h2) = if node.held.is_some() {
                            (c0, node.held)
                        } else {
                            (c0, vis_q.get(qs + 1).copied())
                        };
                        if c_nh2.is_none() && c_h2.is_none() {
                            continue;
                        }
                        pgen.generate_for_state(fst, &node.board, c_nh2, c_h2, &mut child_places);
                        for &fp in &child_places {
                            let mut b2 = node.board;
                            let o = &fst.shapes[fp.color_idx as usize].orients[fp.tf.2 as usize];
                            let (l2, ds2, _) = b2.place_and_sift(o, fp.norm_i, fp.norm_j);
                            if b2.rows >= 20 {
                                continue;
                            }
                            let rem2 = node.rem_g.saturating_sub(ds2 as u16);
                            let (held2, nqs) = if node.held.is_some() {
                                if fp.did_hold {
                                    (c0, qs + 1)
                                } else {
                                    (node.held, qs + 1)
                                }
                            } else if fp.did_hold {
                                (c0, qs + 2)
                            } else {
                                (None, qs + 1)
                            };
                            if rem2 == 0 {
                                let win_sc = -1000.0 + (d as f32);
                                root_best[node.root_idx as usize] =
                                    root_best[node.root_idx as usize].min(win_sc);
                                continue;
                            }
                            let mut next5 = [7u8; 5];
                            for k in 0..5 {
                                if nqs + k < vis_q.len() {
                                    next5[k] = vis_q[nqs + k];
                                }
                            }
                            pack_move_rec(&mut child_packed, &b2, rem2, held2, next5, bag_mask, l2, ds2);
                            if let Some(sm) = bc4 {
                                if alpha < 1.0 {
                                    let rem_vis = if nqs < vis_q.len() {
                                        &vis_q[nqs..]
                                    } else {
                                        &[]
                                    };
                                    let in_hand2 = held2.or_else(|| rem_vis.first().copied());
                                    let avail2 = avail_mask_from_vis(held2, rem_vis, bag_mask);
                                    let bv = (sm.evaluate_board_with_bag(&b2, rem2, in_hand2, avail2)
                                        as f32
                                        * 0.01)
                                        .clamp(-50.0, 500.0);
                                    child_bc4.push(bv);
                                }
                            }
                            child_meta.push((
                                LookNode {
                                    board: b2,
                                    held: held2,
                                    q_start: nqs as u8,
                                    rem_g: rem2,
                                    root_idx: node.root_idx,
                                    score: 0.0,
                                    won: false,
                                },
                                l2,
                            ));
                        }
                    }

                    if child_meta.is_empty() {
                        break;
                    }
                    let c_evals = client.eval_batch(&child_packed);
                    for (ci, (cn, _)) in child_meta.iter_mut().enumerate() {
                        let rv = c_evals[ci].1;
                        cn.score = if alpha < 1.0 && !child_bc4.is_empty() {
                            (1.0 - alpha) * child_bc4[ci] + alpha * rv
                        } else {
                            rv
                        };
                    }

                    if d + 1 == depth {
                        for (cn, _) in &child_meta {
                            let ri = cn.root_idx as usize;
                            if cn.score < root_best[ri] {
                                root_best[ri] = cn.score;
                            }
                        }
                        break;
                    }

                    // Keep top beam_w children per root and spawn CRN cheese for next ply
                    let ply_seed = splitmix64(&mut rng);
                    let mut per_root: Vec<Vec<(LookNode, u8)>> = vec![Vec::new(); kr];
                    for item in child_meta.drain(..) {
                        per_root[item.0.root_idx as usize].push(item);
                    }
                    frontier.clear();
                    for mut bucket in per_root {
                        bucket.sort_unstable_by(|a, b| a.0.score.total_cmp(&b.0.score));
                        let mut kept_n = 0usize;
                        for (mut cn, l2) in bucket {
                            let mut r_loc = ply_seed;
                            if spawn_crn_cheese(&mut cn.board, cn.rem_g, l2, &mut r_loc) {
                                frontier.push(cn);
                                kept_n += 1;
                                if kept_n >= beam_w {
                                    break;
                                }
                            }
                        }
                    }
                }

                // Replace root scores with multi-ply lookahead scores
                for s in &mut scores {
                    *s += 500.0;
                }
                for (ri_slot, &orig_idx) in kept_roots.iter().enumerate() {
                    if root_best[ri_slot] < 1e5 {
                        scores[orig_idx] = root_best[ri_slot];
                    }
                }
            }

            let pick = if temp <= 0.0 {
                scores
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            } else {
                let min_s = scores.iter().copied().fold(f32::INFINITY, f32::min);
                let inv_t = 1.0f64 / (temp as f64);
                let mut sum_w = 0.0f64;
                let mut probs = Vec::with_capacity(scores.len());
                for &s in &scores {
                    let w = (-((s - min_s) as f64) * inv_t).exp();
                    probs.push(w);
                    sum_w += w;
                }
                let u = rand_f64(&mut rng) * sum_w;
                let mut acc = 0.0f64;
                let mut p = probs.len() - 1;
                for (i, &w) in probs.iter().enumerate() {
                    acc += w;
                    if u <= acc {
                        p = i;
                        break;
                    }
                }
                p
            };
            if pieces < debug_steps {
                eprintln!(
                    "  [dbg s={} step={}] n={} b0.rows={} g={} rem_g={} val=[{:.2},{:.2}] nan={} pick={} s={:.2}",
                    seed, pieces, tmp_places.len(), b0.rows, g, rem_g, min_v, max_v, n_nan, pick, scores[pick]
                );
            }
            pick
        };

        if record && tmp_places.len() <= 255 {
            decs.push(RecordedDec {
                step: pieces as u16,
                nds_so_far: nds as u16,
                n_moves: tmp_places.len() as u8,
                chosen_idx: chosen_idx as u8,
                moves_raw: packed.clone(),
            });
        }

        let chosen = tmp_places[chosen_idx];
        let mut inputs = match ai.inputs_for_place(&snap.matrix, chosen) {
            Some(inp) => inp,
            None => {
                topout = true;
                top_reason = "no_inputs";
                break;
            }
        };
        inputs.pop();
        stacker.run(inputs);
        let (lines_cleared, ds) = stacker.hard_drop();
        nds += lines_cleared.saturating_sub(ds);
        if ds == 0 {
            zero_ds += 1;
        }
        ds_total += ds;
        pieces += 1;
    }

    if ds_total < 100 {
        topout = true;
        if top_reason == "ok" {
            top_reason = if pieces >= 350 { "max_pcs" } else { "dead" };
        }
    }

    GameResult {
        seed,
        group_id,
        pcs: pieces,
        nds,
        ds_total,
        zero_ds,
        topout,
        top_reason,
        decs,
    }
}

fn write_bfgr0001(path: &str, games: &[GameResult]) {
    let f = File::create(path).unwrap_or_else(|e| panic!("create {}: {}", path, e));
    let mut w = BufWriter::new(f);
    w.write_all(b"BFGR0001").unwrap();
    w.write_all(&(games.len() as u32).to_le_bytes()).unwrap();
    let total_decs: u32 = games.iter().map(|g| g.decs.len() as u32).sum();
    w.write_all(&total_decs.to_le_bytes()).unwrap();

    for g in games {
        // Game header: 16 bytes
        // seed: u32, group_id: u16, final_pcs: u16, final_nds: u16, n_decs: u16, topout: u8, ds_total: u8, pad: [u8; 2]
        w.write_all(&(g.seed as u32).to_le_bytes()).unwrap();
        w.write_all(&(g.group_id as u16).to_le_bytes()).unwrap();
        w.write_all(&(g.pcs as u16).to_le_bytes()).unwrap();
        w.write_all(&(g.nds as u16).to_le_bytes()).unwrap();
        w.write_all(&(g.decs.len() as u16).to_le_bytes()).unwrap();
        w.write_all(&[
            if g.topout { 1u8 } else { 0u8 },
            g.ds_total.min(100) as u8,
            0,
            0,
        ])
        .unwrap();

        for d in &g.decs {
            // Dec header: 8 bytes
            // step: u16, nds_so_far: u16, n_moves: u8, chosen_idx: u8, pad: [u8; 2]
            w.write_all(&d.step.to_le_bytes()).unwrap();
            w.write_all(&d.nds_so_far.to_le_bytes()).unwrap();
            w.write_all(&[d.n_moves, d.chosen_idx, 0, 0]).unwrap();
            w.write_all(&d.moves_raw).unwrap();
        }
    }
    w.flush().unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut sock = String::from("/tmp/beam_resnet.sock");
    let mut seed_start: u64 = 101;
    let mut n_seeds: usize = 5;
    let mut group_size: usize = 1;
    let mut temp: f32 = 0.0;
    let mut alpha: f32 = 1.0;
    let mut bc4_model: Option<String> = None;
    let mut threads: usize = 8;
    let mut dump_bin: Option<String> = None;
    let mut verbose = false;
    let mut debug_steps: usize = 0;
    let mut depth: usize = 1;
    let mut beam_w: usize = 4;
    let mut top_roots: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sock" => {
                i += 1;
                sock = args[i].clone();
            }
            "--seed-start" => {
                i += 1;
                seed_start = args[i].parse().unwrap();
            }
            "--n-seeds" => {
                i += 1;
                n_seeds = args[i].parse().unwrap();
            }
            "--group-size" => {
                i += 1;
                group_size = args[i].parse().unwrap();
            }
            "--temp" => {
                i += 1;
                temp = args[i].parse().unwrap();
            }
            "--alpha" => {
                i += 1;
                let a: f32 = args[i].parse().unwrap();
                alpha = if a > 1.0 { a / 100.0 } else { a };
            }
            "--bc4-model" => {
                i += 1;
                bc4_model = Some(args[i].clone());
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--dump-bin" => {
                i += 1;
                dump_bin = Some(args[i].clone());
            }
            "--debug-steps" => {
                i += 1;
                debug_steps = args[i].parse().unwrap();
            }
            "--depth" => {
                i += 1;
                depth = args[i].parse().unwrap();
            }
            "--beam" => {
                i += 1;
                beam_w = args[i].parse().unwrap();
            }
            "--top-roots" => {
                i += 1;
                top_roots = args[i].parse().unwrap();
            }
            "--verbose" => {
                verbose = true;
            }
            other => {
                eprintln!("Unknown arg: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let fst = Arc::new(FastShapeTable::srs());
    let bc4 = bc4_model.as_deref().map(|p| {
        let mut sm = SpatialValueModel::load_from_file(p).expect("load bc4 spatial model");
        sm.prepare_fast();
        Arc::new(sm)
    });

    let total_games = n_seeds * group_size;
    let jobs: Vec<(u64, usize)> = (0..n_seeds)
        .flat_map(|si| {
            let s = seed_start + si as u64;
            (0..group_size).map(move |g| (s, g))
        })
        .collect();
    let jobs = Arc::new(jobs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let results: Arc<Mutex<Vec<GameResult>>> = Arc::new(Mutex::new(Vec::with_capacity(total_games)));
    let record = dump_bin.is_some();

    let done_cnt = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let n_threads = threads.min(total_games).max(1);
    let mut handles = Vec::with_capacity(n_threads);
    for _ in 0..n_threads {
        let sock_c = sock.clone();
        let fst_c = Arc::clone(&fst);
        let bc4_c = bc4.clone();
        let jobs_c = Arc::clone(&jobs);
        let idx_c = Arc::clone(&next_idx);
        let done_c = Arc::clone(&done_cnt);
        let res_c = Arc::clone(&results);
        handles.push(thread::spawn(move || {
            let mut client = ResNetClient::connect(&sock_c);
            loop {
                let k = idx_c.fetch_add(1, Ordering::Relaxed);
                if k >= jobs_c.len() {
                    break;
                }
                let (seed, gid) = jobs_c[k];
                let r = play_one_game(
                    seed,
                    gid,
                    &mut client,
                    &fst_c,
                    bc4_c.as_deref(),
                    alpha,
                    temp,
                    depth,
                    beam_w,
                    top_roots,
                    record,
                    if k == 0 { debug_steps } else { 0 },
                );
                res_c.lock().unwrap().push(r);
                let d = done_c.fetch_add(1, Ordering::Relaxed) + 1;
                if total_games >= 16 && (d % 8 == 0 || d == total_games) {
                    let el = t0.elapsed().as_secs_f64();
                    println!(
                        "  [progress] {}/{} games ({:.1}s, {:.2} g/s)",
                        d,
                        total_games,
                        el,
                        d as f64 / el.max(1e-6)
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let wall = t0.elapsed().as_secs_f64();

    let mut games = Arc::try_unwrap(results).ok().unwrap().into_inner().unwrap();
    games.sort_by_key(|g| (g.seed, g.group_id));

    let ok_games: Vec<&GameResult> = games.iter().filter(|g| !g.topout).collect();
    let n_top = games.len() - ok_games.len();
    let mean_pcs = if ok_games.is_empty() {
        0.0
    } else {
        ok_games.iter().map(|g| g.pcs as f64).sum::<f64>() / ok_games.len() as f64
    };
    let min_pcs = ok_games.iter().map(|g| g.pcs).min().unwrap_or(0);
    let max_pcs = ok_games.iter().map(|g| g.pcs).max().unwrap_or(0);
    let mean_nds = if ok_games.is_empty() {
        0.0
    } else {
        ok_games.iter().map(|g| g.nds as f64).sum::<f64>() / ok_games.len() as f64
    };
    let le175 = ok_games.iter().filter(|g| g.pcs <= 175).count();
    let le170 = ok_games.iter().filter(|g| g.pcs <= 170).count();
    let le165 = ok_games.iter().filter(|g| g.pcs <= 165).count();
    let le161 = ok_games.iter().filter(|g| g.pcs <= 161).count();

    println!(
        "=== grpo_rollout seeds={}..={} (n={} x G={} = {} games) d={} w={} kr={} temp={:.2} alpha={:.2} threads={} ===",
        seed_start,
        seed_start + n_seeds as u64 - 1,
        n_seeds,
        group_size,
        total_games,
        depth,
        beam_w,
        top_roots,
        temp,
        alpha,
        n_threads
    );
    println!(
        "  ok={}/{} top={} ({:.1}%) | mean={:.2} min={} max={} nds={:.2} | <=175:{} <=170:{} <=165:{} <=161:{} | {:.2}s ({:.2} g/s)",
        ok_games.len(),
        games.len(),
        n_top,
        100.0 * n_top as f64 / games.len() as f64,
        mean_pcs,
        min_pcs,
        max_pcs,
        mean_nds,
        le175,
        le170,
        le165,
        le161,
        wall,
        games.len() as f64 / wall.max(1e-6),
    );

    if group_size > 1 {
        let mut best_sum = 0.0f64;
        let mut worst_sum = 0.0f64;
        let mut ok_seeds = 0usize;
        for chunk in games.chunks(group_size) {
            let ok_c: Vec<usize> = chunk.iter().filter(|g| !g.topout).map(|g| g.pcs).collect();
            if !ok_c.is_empty() {
                best_sum += *ok_c.iter().min().unwrap() as f64;
                worst_sum += *ok_c.iter().max().unwrap() as f64;
                ok_seeds += 1;
            }
        }
        if ok_seeds > 0 {
            let best_m = best_sum / ok_seeds as f64;
            let worst_m = worst_sum / ok_seeds as f64;
            println!(
                "  group stats (ok_seeds={}/{}): best_of_{}={:.2} worst_of_{}={:.2} spread={:.2} (mean-best={:.2})",
                ok_seeds,
                n_seeds,
                group_size,
                best_m,
                group_size,
                worst_m,
                worst_m - best_m,
                mean_pcs - best_m
            );
        }
    } else if verbose || n_seeds <= 25 {
        let s: Vec<String> = games
            .iter()
            .map(|g| {
                if g.topout {
                    format!("{}:TOP({},{},ds={})", g.seed, g.pcs, g.top_reason, g.ds_total)
                } else {
                    format!("{}:{}", g.seed, g.pcs)
                }
            })
            .collect();
        println!("  seeds: [{}]", s.join(", "));
    }

    if let Some(ref path) = dump_bin {
        write_bfgr0001(path, &games);
        let sz = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!(
            "  dumped BFGR0001 -> {} ({:.1} MB, {} games)",
            path,
            sz as f64 / 1e6,
            games.len()
        );
    }
}
