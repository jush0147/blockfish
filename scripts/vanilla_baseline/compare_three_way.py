#!/usr/bin/env python3
"""Generate a rigorous 3-way comparison report on identical seeds (100001..=100100):
  1. Vanilla Upstream Blockfish (739953f9, B* 50/5,10,10,10, Legal p=5)
  2. BC-4 Mass Legal M5005 (939cb506, spatial_bc4.txt + beam.rs REAL FULL-MLP, Legal p=5)
  3. Champion ResNet (polaris195_m5005_resnet_c48b4_u.pt + beam.rs 2-stage, Legal p=5)
"""

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional


def percentile(sorted_vals: List[float], p: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def load_seed_map(jsonl_path: Path, s0: int, s1: int) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        seed = int(rec["seed"])
        if s0 <= seed <= s1 and seed not in out:
            out[seed] = rec
    return out


def dist_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    completed = [r for r in records if r.get("status") == "completed" and r.get("completed_100l")]
    topouts = [r for r in records if not (r.get("status") == "completed" and r.get("completed_100l"))]
    pcs = sorted(int(r["pieces"]) for r in completed)
    times = [float(r["elapsed_sec"]) for r in records if r.get("elapsed_sec") is not None]
    avg_ms_list = [
        float(r["diagnostics"]["avg_move_ms"])
        for r in records
        if r.get("diagnostics") and "avg_move_ms" in r["diagnostics"]
    ]
    p95_ms_list = [
        float(r["diagnostics"]["p95_move_ms"])
        for r in records
        if r.get("diagnostics") and "p95_move_ms" in r["diagnostics"]
    ]
    # Fallback avg move latency from elapsed_sec / pieces if avg_move_ms not recorded
    inferred_ms = [
        1000.0 * float(r["elapsed_sec"]) / max(1, int(r["pieces"]))
        for r in records
        if r.get("elapsed_sec") is not None and r.get("pieces")
    ]

    thresholds = {}
    for t in [180, 175, 170, 168, 165, 162, 161]:
        cnt = sum(1 for p in pcs if p <= t)
        thresholds[t] = (cnt, 100.0 * cnt / total if total else 0.0)

    best = min(completed, key=lambda r: (int(r["pieces"]), int(r["seed"]))) if completed else None
    return {
        "total": total,
        "completed": len(completed),
        "topouts": len(topouts),
        "completion_pct": 100.0 * len(completed) / total if total else 0.0,
        "topout_pct": 100.0 * len(topouts) / total if total else 0.0,
        "mean": statistics.mean(pcs) if pcs else None,
        "median": percentile(pcs, 50),
        "std": statistics.stdev(pcs) if len(pcs) > 1 else 0.0,
        "min": pcs[0] if pcs else None,
        "max": pcs[-1] if pcs else None,
        "p1": percentile(pcs, 1),
        "p5": percentile(pcs, 5),
        "p10": percentile(pcs, 10),
        "thresholds": thresholds,
        "mean_sec": statistics.mean(times) if times else None,
        "total_sec": sum(times) if times else None,
        "mean_move_ms": statistics.mean(avg_ms_list) if avg_ms_list else (statistics.mean(inferred_ms) if inferred_ms else None),
        "mean_p95_move_ms": statistics.mean(p95_ms_list) if p95_ms_list else None,
        "best_seed": int(best["seed"]) if best else None,
        "best_pieces": int(best["pieces"]) if best else None,
        "best_lines": int(best["lines_cleared"]) if best else None,
    }


def paired_compare(
    name_a: str,
    map_a: Dict[int, Dict[str, Any]],
    name_b: str,
    map_b: Dict[int, Dict[str, Any]],
    seeds: List[int],
) -> Dict[str, Any]:
    wins_a = 0
    wins_b = 0
    ties = 0
    deltas_a_minus_b: List[int] = []
    both_completed = 0

    for s in seeds:
        ra = map_a[s]
        rb = map_b[s]
        ca = bool(ra.get("completed_100l"))
        cb = bool(rb.get("completed_100l"))
        if ca and cb:
            both_completed += 1
            pa = int(ra["pieces"])
            pb = int(rb["pieces"])
            deltas_a_minus_b.append(pa - pb)
            if pa < pb:
                wins_a += 1
            elif pb < pa:
                wins_b += 1
            else:
                ties += 1
        elif ca and not cb:
            wins_a += 1
        elif cb and not ca:
            wins_b += 1
        else:
            ties += 1

    return {
        "pair": f"{name_a} vs {name_b}",
        "n_seeds": len(seeds),
        "both_completed": both_completed,
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
        "mean_delta_a_minus_b": round(statistics.mean(deltas_a_minus_b), 4) if deltas_a_minus_b else None,
        "median_delta_a_minus_b": percentile(sorted(deltas_a_minus_b), 50) if deltas_a_minus_b else None,
    }


def fmt(v: Optional[float], digits: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vanilla-jsonl", required=True)
    parser.add_argument("--bc4-jsonl", required=True)
    parser.add_argument("--champion-jsonl", required=True)
    parser.add_argument("--seed-start", type=int, default=100001)
    parser.add_argument("--seed-end", type=int, default=100100)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    s0, s1 = args.seed_start, args.seed_end
    seeds = list(range(s0, s1 + 1))

    v_map = load_seed_map(Path(args.vanilla_jsonl), s0, s1)
    b_map = load_seed_map(Path(args.bc4_jsonl), s0, s1)
    c_map = load_seed_map(Path(args.champion_jsonl), s0, s1)

    for label, mp in [("Vanilla", v_map), ("BC-4", b_map), ("Champion", c_map)]:
        missing = [s for s in seeds if s not in mp]
        if missing:
            raise SystemExit(f"{label} is missing {len(missing)} seeds in {s0}..={s1}: {missing[:10]}")

    v_st = dist_stats([v_map[s] for s in seeds])
    b_st = dist_stats([b_map[s] for s in seeds])
    c_st = dist_stats([c_map[s] for s in seeds])

    p_vb = paired_compare("Vanilla", v_map, "BC-4", b_map, seeds)
    p_vc = paired_compare("Vanilla", v_map, "Champion", c_map, seeds)
    p_cb = paired_compare("Champion", c_map, "BC-4", b_map, seeds)

    payload = {
        "seed_range": [s0, s1],
        "n_seeds": len(seeds),
        "vanilla": v_st,
        "bc4": b_st,
        "champion": c_st,
        "paired": [p_vb, p_vc, p_cb],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Three-Way Legal 100L Baseline Comparison (`seeds {s0}..={s1}`, N={len(seeds)})",
        "",
        "## 1. Distribution & Survival Statistics",
        "| Metric | Vanilla Blockfish (`50/5,10,10,10`) | BC-4 Mass Legal M5005 | Champion ResNet |",
        "|---|---:|---:|---:|",
        f"| Completed 100L / Total | {v_st['completed']}/{v_st['total']} ({v_st['completion_pct']:.1f}%) | {b_st['completed']}/{b_st['total']} ({b_st['completion_pct']:.1f}%) | {c_st['completed']}/{c_st['total']} ({c_st['completion_pct']:.1f}%) |",
        f"| Topout Rate | {v_st['topouts']} ({v_st['topout_pct']:.1f}%) | {b_st['topouts']} ({b_st['topout_pct']:.1f}%) | {c_st['topouts']} ({c_st['topout_pct']:.1f}%) |",
        f"| Mean Pieces (Completed) | {fmt(v_st['mean'])} | {fmt(b_st['mean'])} | **{fmt(c_st['mean'])}** |",
        f"| Median (P50) | {fmt(v_st['median'], 1)} | {fmt(b_st['median'], 1)} | {fmt(c_st['median'], 1)} |",
        f"| Std Dev | {fmt(v_st['std'])} | {fmt(b_st['std'])} | {fmt(c_st['std'])} |",
        f"| Min (PB) | **{v_st['min']}** (seed `{v_st['best_seed']}`) | **{b_st['min']}** (seed `{b_st['best_seed']}`) | **{c_st['min']}** (seed `{c_st['best_seed']}`) |",
        f"| Max | {v_st['max']} | {b_st['max']} | {c_st['max']} |",
        f"| P1 | {fmt(v_st['p1'], 2)} | {fmt(b_st['p1'], 2)} | {fmt(c_st['p1'], 2)} |",
        f"| P5 | {fmt(v_st['p5'], 2)} | {fmt(b_st['p5'], 2)} | {fmt(c_st['p5'], 2)} |",
        f"| P10 | {fmt(v_st['p10'], 2)} | {fmt(b_st['p10'], 2)} | {fmt(c_st['p10'], 2)} |",
        "",
        "## 2. Extreme-Low Piece Thresholds (Count / % of 100 Games)",
        "| Threshold | Vanilla Blockfish | BC-4 M5005 | Champion ResNet |",
        "|---|---:|---:|---:|",
    ]
    for t in [180, 175, 170, 168, 165, 162, 161]:
        vc, vr = v_st["thresholds"][t]
        bc, br = b_st["thresholds"][t]
        cc, cr = c_st["thresholds"][t]
        lines.append(f"| `<= {t}` | {vc} ({vr:.1f}%) | {bc} ({br:.1f}%) | {cc} ({cr:.1f}%) |")

    lines.extend([
        "",
        "## 3. Paired Head-to-Head on Identical Seeds (`100001..=100100`)",
        "| Matchup (A vs B) | A Wins | Ties | B Wins | Mean Δ (A - B, Completed Pairs) | Median Δ (A - B) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for p in [p_vb, p_vc, p_cb]:
        lines.append(
            f"| {p['pair']} | {p['wins_a']} | {p['ties']} | {p['wins_b']} | {p['mean_delta_a_minus_b']:+.2f} | {p['median_delta_a_minus_b']:+.1f} |"
            if p["mean_delta_a_minus_b"] is not None
            else f"| {p['pair']} | {p['wins_a']} | {p['ties']} | {p['wins_b']} | N/A | N/A |"
        )

    lines.extend([
        "",
        "## 4. Runtime & Per-Move Latency (Hardware Caveat Applies)",
        "| Metric | Vanilla Blockfish (GH Actions CPU) | BC-4 M5005 (GH Actions CPU) | Champion ResNet (Colab GPU+CPU) |",
        "|---|---:|---:|---:|",
        f"| Mean Time / Game (s) | {fmt(v_st['mean_sec'])} | {fmt(b_st['mean_sec'])} | {fmt(c_st['mean_sec'])} |",
        f"| Mean Move Latency (ms) | {fmt(v_st['mean_move_ms'], 1)} | {fmt(b_st['mean_move_ms'], 1)} (est.) | {fmt(c_st['mean_move_ms'], 1)} (est.) |",
        f"| Mean P95 Move Latency (ms) | {fmt(v_st['mean_p95_move_ms'], 1)} | N/A | N/A |",
        "",
        "> **Hardware Caveat**: Vanilla Blockfish and BC-4 ran on GitHub Actions standard 4-vCPU Linux runners (4 games parallel/runner), whereas Champion ResNet ran on Colab GPU+CPU. Wall times are for operational cost reference, not apples-to-apples speed benchmarks.",
    ])

    md = "\n".join(lines) + "\n"
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
