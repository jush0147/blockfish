use blockfish::{
    ai::fast::{color_to_idx, FastBoard, FastShapeTable},
    Color,
};
use serde::Deserialize;
use std::convert::TryFrom;

#[derive(Deserialize)]
struct CompactGame {
    id: u64,
    init_holes: Vec<u8>,
    spawn_holes: Vec<u8>,
    pieces: String,
    moves: Vec<[u8; 6]>,
    #[serde(default)]
    overrides: Vec<(u16, u8, u8, Vec<u16>)>,
}

#[derive(Default, Clone)]
struct GameMetrics {
    pcs: usize,
    nds: usize,
    nds_on_ds: usize,   // non-garbage lines cleared on moves where ds > 0 (e.g. double clearing 1g + 1s)
    nds_on_0ds: usize,  // non-garbage lines cleared on moves where ds == 0 (skims)
    n_ds_moves: usize,
    ds1_moves: usize,
    ds2_moves: usize,
    ds3p_moves: usize,
    n_0ds: usize,
    zds_cov: usize,
    zds_o: usize,
    zds_nar: usize,
    zds_wide: usize,
    zds_end: usize,
    cov_nxt: usize,
    hold_moves: usize,
    avg_stack_cells: f64,
    avg_enclosed_holes: f64,
    final_cells: usize,
    early_pcs: usize, // moves while rem_g in 68..=100 (first 33g)
    mid_pcs: usize,   // moves while rem_g in 34..=67 (mid 34g)
    late_pcs: usize,  // moves while rem_g in 1..=33  (last 33g)
}

fn h1_stats(b: &FastBoard) -> (Option<usize>, usize, usize, usize, usize) {
    let g = b.garbage_rows as usize;
    let mut cells_above = 0usize;
    let mut col_h = [0usize; 10];
    for r in 0..b.rows as usize {
        let row = b.data[r] & 0x3FF;
        if r >= g {
            cells_above += row.count_ones() as usize;
        }
        for c in 0..10 {
            if (row & (1u16 << c)) != 0 {
                col_h[c] = r + 1;
            }
        }
    }
    // Enclosed player holes above garbage
    let mut enclosed = 0usize;
    for c in 0..10 {
        let top = col_h[c];
        if top > g {
            for r in g..top.saturating_sub(1) {
                if (b.data[r] & (1u16 << c)) == 0 {
                    enclosed += 1;
                }
            }
        }
    }
    if g == 0 {
        return (None, 0, 0, cells_above, enclosed);
    }
    let h1 = (!b.data[g - 1] & 0x3FF).trailing_zeros() as usize;
    if h1 >= 10 {
        return (None, 0, 0, cells_above, enclosed);
    }
    let mut blocks_over = 0usize;
    for r in g..b.rows as usize {
        if (b.data[r] & (1u16 << h1)) != 0 {
            blocks_over += 1;
        }
    }
    let lh = if h1 == 0 { 99 } else { col_h[h1 - 1].saturating_sub(g) };
    let rh = if h1 == 9 { 99 } else { col_h[h1 + 1].saturating_sub(g) };
    let chute_min = lh.min(rh);
    (Some(h1), blocks_over, chute_min, cells_above, enclosed)
}

fn analyze_game(g: &CompactGame, fst: &FastShapeTable) -> Option<GameMetrics> {
    if !g.overrides.is_empty() {
        return None;
    }
    let pieces: Vec<u8> = g
        .pieces
        .chars()
        .map(|ch| color_to_idx(Color::try_from(ch).expect("piece char")) as u8)
        .collect();
    let mut b = FastBoard::empty();
    for (r, &h) in g.init_holes.iter().enumerate() {
        b.data[r] = 0xFFFFu16 & !(1u16 << h);
    }
    b.rows = g.init_holes.len() as u8;
    b.garbage_rows = g.init_holes.len() as u8;

    let mut rem_g = 100usize;
    let mut held: Option<u8> = None;
    let mut q_pos = 0usize;
    let mut spawn_cursor = 0usize;

    let mut gm = GameMetrics::default();
    let mut cells_sum = 0usize;
    let mut enc_sum = 0usize;

    for mv in &g.moves {
        let did_hold = mv[0] != 0;
        let color_idx = mv[1];
        let rot = mv[2];
        if rot == 255 {
            return None;
        }
        let norm_i = mv[3] as i16;
        let norm_j = mv[4] as i16;
        let spawn_after = mv[5] as usize;

        if rem_g >= 68 {
            gm.early_pcs += 1;
        } else if rem_g >= 34 {
            gm.mid_pcs += 1;
        } else {
            gm.late_pcs += 1;
        }

        let g_rows = b.garbage_rows as usize;
        let (_, blocks_over, chute_min, cells_above, enclosed) = h1_stats(&b);
        cells_sum += cells_above;
        enc_sum += enclosed;

        let cur_idx = pieces[q_pos];
        let hold_opt = held.or_else(|| pieces.get(q_pos + 1).copied());
        let placed_idx = color_idx;
        if did_hold {
            gm.hold_moves += 1;
        }

        let o = &fst.shapes[color_idx as usize].orients[rot as usize];
        let (lines_u8, ds_u8, _) = b.place_and_sift(o, norm_i, norm_j);
        let lines = lines_u8 as usize;
        let ds = ds_u8 as usize;
        let nds_step = lines.saturating_sub(ds);
        gm.nds += nds_step;
        gm.pcs += 1;
        rem_g = rem_g.saturating_sub(ds);

        if did_hold {
            if held.is_some() {
                held = Some(pieces[q_pos]);
                q_pos += 1;
            } else {
                held = Some(pieces[q_pos]);
                q_pos += 2;
            }
        } else {
            q_pos += 1;
        }

        if spawn_after > 0 {
            let old_rows = b.rows as usize;
            for r in (0..old_rows).rev() {
                b.data[r + spawn_after] = b.data[r];
            }
            for k in 0..spawn_after {
                let h = g.spawn_holes[spawn_cursor];
                spawn_cursor += 1;
                b.data[spawn_after - 1 - k] = 0xFFFFu16 & !(1u16 << h);
            }
            b.rows = (old_rows + spawn_after) as u8;
            b.garbage_rows = b.garbage_rows.saturating_add(spawn_after as u8);
        }

        if ds > 0 {
            gm.n_ds_moves += 1;
            gm.nds_on_ds += nds_step;
            if ds == 1 {
                gm.ds1_moves += 1;
            } else if ds == 2 {
                gm.ds2_moves += 1;
            } else {
                gm.ds3p_moves += 1;
            }
            let (_, new_bo, _, _, _) = h1_stats(&b);
            if new_bo > 0 {
                gm.cov_nxt += 1;
            }
        } else {
            gm.n_0ds += 1;
            gm.nds_on_0ds += nds_step;
            if rem_g <= 7 && rem_g == g_rows {
                gm.zds_end += 1;
            } else if blocks_over > 0 {
                gm.zds_cov += 1;
            } else {
                let is_o = placed_idx == 3; // I=0,J=1,L=2,O=3,S=4,T=5,Z=6
                let has_i = cur_idx == 0 || hold_opt == Some(0);
                if is_o {
                    gm.zds_o += 1;
                } else if chute_min >= 1 && !has_i {
                    gm.zds_nar += 1;
                } else {
                    gm.zds_wide += 1;
                }
            }
        }
    }
    if rem_g != 0 {
        return None;
    }
    let (_, _, _, final_cells, _) = h1_stats(&b);
    gm.final_cells = final_cells;
    gm.avg_stack_cells = cells_sum as f64 / gm.pcs.max(1) as f64;
    gm.avg_enclosed_holes = enc_sum as f64 / gm.pcs.max(1) as f64;
    Some(gm)
}

fn summarize(label: &str, v: &[GameMetrics]) {
    let n = v.len() as f64;
    if v.is_empty() {
        return;
    }
    let avg = |f: fn(&GameMetrics) -> f64| v.iter().map(f).sum::<f64>() / n;
    let pcs = avg(|m| m.pcs as f64);
    let nds = avg(|m| m.nds as f64);
    let nds_ds = avg(|m| m.nds_on_ds as f64);
    let nds_0 = avg(|m| m.nds_on_0ds as f64);
    let n_ds = avg(|m| m.n_ds_moves as f64);
    let ds1 = avg(|m| m.ds1_moves as f64);
    let ds2 = avg(|m| m.ds2_moves as f64);
    let ds3p = avg(|m| m.ds3p_moves as f64);
    let n_0 = avg(|m| m.n_0ds as f64);
    let cov = avg(|m| m.zds_cov as f64);
    let zo = avg(|m| m.zds_o as f64);
    let nar = avg(|m| m.zds_nar as f64);
    let wide = avg(|m| m.zds_wide as f64);
    let end = avg(|m| m.zds_end as f64);
    let cov_nxt_pct = 100.0 * avg(|m| m.cov_nxt as f64) / n_ds.max(1.0);
    let hold_pct = 100.0 * avg(|m| m.hold_moves as f64) / pcs.max(1.0);
    let avg_c = avg(|m| m.avg_stack_cells);
    let avg_eh = avg(|m| m.avg_enclosed_holes);
    let fin_c = avg(|m| m.final_cells as f64);
    let e_p = avg(|m| m.early_pcs as f64);
    let m_p = avg(|m| m.mid_pcs as f64);
    let l_p = avg(|m| m.late_pcs as f64);

    println!(
        "{:26} (n={:3}) | pcs={:6.2} | ds_mv={:5.2} (ds1={:5.1} ds2={:4.1} ds3+={:3.1}) | 0ds={:5.2} (cov={:4.1} O={:4.1} nar={:4.1} wide={:4.1} end={:3.1})",
        label, v.len(), pcs, n_ds, ds1, ds2, ds3p, n_0, cov, zo, nar, wide, end
    );
    println!(
        "{:26}         | nds={:5.2} (on_ds={:4.1} on_0ds={:4.1}) fin_c={:4.1} | avg_c={:4.1} enc_h={:4.2} cov_nxt={:4.1}% hold={:4.1}% | E/M/L={:.1}/{:.1}/{:.1}",
        "", nds, nds_ds, nds_0, fin_c, avg_c, avg_eh, cov_nxt_pct, hold_pct, e_p, m_p, l_p
    );
}

fn main() {
    let fst = FastShapeTable::new_srs();

    let load_all = |paths: &[&str]| -> Vec<GameMetrics> {
        let mut out = Vec::new();
        for p in paths {
            let raw = std::fs::read_to_string(p).expect("read json");
            let games: Vec<CompactGame> = serde_json::from_str(&raw).expect("parse json");
            for g in &games {
                if let Some(m) = analyze_game(g, &fst) {
                    out.push(m);
                }
            }
        }
        out
    };

    let polaris_all = load_all(&["scripts/polaris195_compact.json", "scripts/polaris_extra71_compact.json"]);
    let polaris_elite: Vec<GameMetrics> = polaris_all.iter().filter(|m| m.pcs <= 175).cloned().collect();
    let polaris_wr: Vec<GameMetrics> = polaris_all.iter().filter(|m| m.pcs <= 165).cloned().collect();

    let champ_all = load_all(&[
        "data/champ_selfplay_b01.json",
        "data/champ_selfplay_b02.json",
        "data/champ_selfplay_b03.json",
        "data/champ_selfplay_b04.json",
    ]);
    let champ_best: Vec<GameMetrics> = champ_all.iter().filter(|m| m.pcs <= 183).cloned().collect();
    let champ_worst: Vec<GameMetrics> = champ_all.iter().filter(|m| m.pcs >= 191).cloned().collect();

    println!("=== Structural Gap Analysis: Polaris (WR/Elite) vs Champion (46 Self-Play Games) ===");
    println!("(Exact mino conservation: P = 25 + 2.5 * nds + final_cells / 4; P = ds_moves + 0ds_moves)\n");
    summarize("Polaris WR (<=165)", &polaris_wr);
    summarize("Polaris Elite (<=175)", &polaris_elite);
    summarize("Polaris All (195+71)", &polaris_all);
    println!();
    summarize("Champion Best (<=183)", &champ_best);
    summarize("Champion All (46 games)", &champ_all);
    summarize("Champion Worst (>=191)", &champ_worst);
}
