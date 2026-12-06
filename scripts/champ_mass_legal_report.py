#!/usr/bin/env python3
"""Aggregate Champion Mass Legal 100L simulation results and paired comparison vs BC-4."""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple


THRESHOLDS = [180, 175, 170, 168, 165, 162, 161]
MILESTONES = [100, 500, 1000, 5000]


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f]))


def stats_summary(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {}
    s = sorted(vals)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / (n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    return {
        "n": n,
        "mean": mean,
        "median": percentile(s, 50.0),
        "std": std,
        "min": float(s[0]),
        "max": float(s[-1]),
        "p1": percentile(s, 1.0),
        "p5": percentile(s, 5.0),
        "p10": percentile(s, 10.0),
        "p25": percentile(s, 25.0),
        "p75": percentile(s, 75.0),
        "p90": percentile(s, 90.0),
        "p95": percentile(s, 95.0),
        "p99": percentile(s, 99.0),
    }


def load_jsonl_dedup(path: Path, official_only: bool = True) -> Tuple[Dict[int, dict], int, int]:
    records: Dict[int, dict] = {}
    raw = 0
    dups = 0
    if not path.exists():
        return records, 0, 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw += 1
            d = json.loads(line)
            seed = int(d["seed"])
            assert not (40001 <= seed <= 40020), f"Sealed test20 seed found: {seed}"
            if official_only and not (100001 <= seed <= 105000):
                continue
            if seed in records:
                dups += 1
                continue
            records[seed] = d
    return records, raw, dups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champ-jsonl", type=Path, required=True)
    ap.add_argument("--bc4-jsonl", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--manifests-dir", type=Path, default=None)
    args = ap.parse_args()

    champ_map, raw_cnt, dup_cnt = load_jsonl_dedup(args.champ_jsonl, official_only=True)
    bc4_map, _, _ = load_jsonl_dedup(args.bc4_jsonl, official_only=True)

    seeds_sorted = sorted(champ_map.keys())
    completed = [champ_map[s] for s in seeds_sorted if champ_map[s].get("completed_100l")]
    topouts = [champ_map[s] for s in seeds_sorted if not champ_map[s].get("completed_100l")]

    champ_pcs = [float(r["pieces"]) for r in completed]
    champ_stats = stats_summary(champ_pcs)

    thresh_stats = {}
    n_comp = len(completed)
    for t in THRESHOLDS:
        cnt = sum(1 for x in champ_pcs if x <= t)
        thresh_stats[f"le_{t}"] = {
            "count": cnt,
            "pct": (100.0 * cnt / n_comp) if n_comp > 0 else 0.0,
        }

    # Paired comparison vs BC-4 (exact same completed official seeds)
    paired_seeds = [
        s for s in seeds_sorted
        if champ_map[s].get("completed_100l")
        and s in bc4_map
        and bc4_map[s].get("completed_100l")
    ]
    paired_champ = [float(champ_map[s]["pieces"]) for s in paired_seeds]
    paired_bc4 = [float(bc4_map[s]["pieces"]) for s in paired_seeds]
    diffs = [c - b for c, b in zip(paired_champ, paired_bc4)]
    wins = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)
    losses = sum(1 for d in diffs if d > 0)
    diff_stats = stats_summary(diffs)
    bc4_paired_stats = stats_summary(paired_bc4)
    diff_se = (diff_stats["std"] / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0

    buckets = [
        ("<= -15", lambda d: d <= -15),
        ("-14..-10", lambda d: -14 <= d <= -10),
        ("-9..-5", lambda d: -9 <= d <= -5),
        ("-4..-1", lambda d: -4 <= d <= -1),
        ("0 (tie)", lambda d: d == 0),
        ("+1..+4", lambda d: 1 <= d <= 4),
        ("+5..+9", lambda d: 5 <= d <= 9),
        (">= +10", lambda d: d >= 10),
    ]
    diff_hist = {
        label: sum(1 for d in diffs if fn(d)) for label, fn in buckets
    }

    # Cumulative PB progression
    pb_prog = []
    best_so_far = None
    for idx, s in enumerate(seeds_sorted, start=1):
        r = champ_map[s]
        if not r.get("completed_100l"):
            continue
        p = int(r["pieces"])
        if best_so_far is None or p < best_so_far:
            best_so_far = p
            pb_prog.append({"games_seen": idx, "seed": s, "pieces": p, "bc4_pieces": bc4_map[s]["pieces"] if s in bc4_map else None})

    # Top 10 best Champion games
    top10 = sorted(completed, key=lambda r: (r["pieces"], r["seed"]))[:10]
    top10_rows = [
        {
            "seed": r["seed"],
            "pieces": r["pieces"],
            "bc4_pieces": bc4_map[r["seed"]]["pieces"] if r["seed"] in bc4_map else None,
            "diff": (r["pieces"] - bc4_map[r["seed"]]["pieces"]) if r["seed"] in bc4_map else None,
            "lines": r["lines_cleared"],
            "nds": r["diagnostics"]["nds"],
            "elapsed_sec": round(r["elapsed_sec"], 1),
        }
        for r in top10
    ]

    # Wall-clock throughput from manifests if available, else sum of game elapsed_sec / 12
    total_wall_sec = 0.0
    manifest_games = 0
    if args.manifests_dir and args.manifests_dir.exists():
        for mp in sorted(args.manifests_dir.glob("*.json")):
            try:
                md = json.loads(mp.read_text(encoding="utf-8"))
                newly_done = int(md.get("completed_count", 0)) - int(md.get("skipped_resume_count", 0))
                if newly_done > 0:
                    total_wall_sec += float(md.get("wall_elapsed_sec", 0.0))
                    manifest_games += newly_done
            except Exception:
                pass
    sum_game_sec = sum(float(r.get("elapsed_sec", 0.0)) for r in completed)
    if total_wall_sec > 0 and manifest_games > 0:
        wall_sec_per_game = total_wall_sec / manifest_games
    else:
        wall_sec_per_game = (sum_game_sec / max(1, n_comp)) / 12.0
        total_wall_sec = wall_sec_per_game * n_comp
    games_per_hr = 3600.0 / wall_sec_per_game if wall_sec_per_game > 0 else 0.0

    rem_est = {}
    for m in MILESTONES:
        rem = max(0, m - n_comp)
        rem_est[str(m)] = {
            "remaining_games": rem,
            "est_hours": round(rem / games_per_hr, 2) if games_per_hr > 0 else None,
        }

    summary = {
        "schema_version": "champ_mass_legal_summary_v1",
        "total_unique_official_seeds": len(seeds_sorted),
        "raw_lines": raw_cnt,
        "duplicates_removed": dup_cnt,
        "completed_100l": n_comp,
        "topouts": len(topouts),
        "champion_stats": champ_stats,
        "thresholds": thresh_stats,
        "paired_vs_bc4": {
            "n": len(paired_seeds),
            "champ_mean": champ_stats.get("mean"),
            "bc4_mean": bc4_paired_stats.get("mean"),
            "delta_mean": diff_stats.get("mean"),
            "delta_se": diff_se,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_pct": (100.0 * wins / len(paired_seeds)) if paired_seeds else 0.0,
            "tie_pct": (100.0 * ties / len(paired_seeds)) if paired_seeds else 0.0,
            "loss_pct": (100.0 * losses / len(paired_seeds)) if paired_seeds else 0.0,
            "diff_stats": diff_stats,
            "diff_histogram": diff_hist,
            "bc4_stats": bc4_paired_stats,
        },
        "pb_progression": pb_prog,
        "top10": top10_rows,
        "compute": {
            "total_wall_sec": round(total_wall_sec, 1),
            "total_wall_hr": round(total_wall_sec / 3600.0, 2),
            "wall_sec_per_game": round(wall_sec_per_game, 2),
            "games_per_hr": round(games_per_hr, 2),
            "remaining_estimates": rem_est,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render concise Markdown report
    lines = [
        f"# Champion Mass Legal 100L Simulation Summary (N={n_comp} / 5000)",
        "",
        "- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)",
        "- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)",
        f"- **Valid Unique Seeds**: `{len(seeds_sorted)}` (Completed: `{n_comp}`, Topouts: `{len(topouts)}`, Duplicates removed: `{dup_cnt}`)",
        "",
        "## 1. Champion Distribution",
        "| Metric | Champion | BC-4 (Paired) |",
        "|---|---:|---:|",
        f"| Mean | **{champ_stats['mean']:.2f}** | {bc4_paired_stats.get('mean', float('nan')):.2f} |",
        f"| Median (P50) | {champ_stats['median']:.1f} | {bc4_paired_stats.get('median', float('nan')):.1f} |",
        f"| Std | {champ_stats['std']:.2f} | {bc4_paired_stats.get('std', float('nan')):.2f} |",
        f"| Min (PB) / Max | **{int(champ_stats['min'])}** / {int(champ_stats['max'])} | {int(bc4_paired_stats.get('min', 0))} / {int(bc4_paired_stats.get('max', 0))} |",
        f"| P1 / P5 / P10 | {champ_stats['p1']:.1f} / {champ_stats['p5']:.1f} / {champ_stats['p10']:.1f} | {bc4_paired_stats.get('p1', float('nan')):.1f} / {bc4_paired_stats.get('p5', float('nan')):.1f} / {bc4_paired_stats.get('p10', float('nan')):.1f} |",
        "",
        "## 2. Threshold Counts & Rates",
        "| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in THRESHOLDS:
        c_cnt = thresh_stats[f"le_{t}"]["count"]
        c_pct = thresh_stats[f"le_{t}"]["pct"]
        b_cnt = sum(1 for x in paired_bc4 if x <= t)
        b_pct = (100.0 * b_cnt / len(paired_bc4)) if paired_bc4 else 0.0
        lines.append(f"| `<= {t}` | {c_cnt} | {c_pct:.2f}% | {b_cnt} | {b_pct:.2f}% |")

    lines += [
        "",
        f"## 3. Paired Comparison vs BC-4 (Same {len(paired_seeds)} Seeds)",
        f"- **Mean Diff (`Champ - BC4`)**: **`{diff_stats['mean']:+.2f} ± {diff_se:.2f}`** (95% CI: `[{diff_stats['mean'] - 1.96*diff_se:+.2f}, {diff_stats['mean'] + 1.96*diff_se:+.2f}]`)",
        f"- **W / T / L**: **`{wins}` W ({100.0*wins/max(1,len(paired_seeds)):.1f}%)** / `{ties}` T ({100.0*ties/max(1,len(paired_seeds)):.1f}%) / `{losses}` L ({100.0*losses/max(1,len(paired_seeds)):.1f}%)",
        f"- **Diff Quantiles**: Min `{diff_stats['min']:+.0f}` | P10 `{diff_stats['p10']:+.1f}` | P25 `{diff_stats['p25']:+.1f}` | Median `{diff_stats['median']:+.1f}` | P75 `{diff_stats['p75']:+.1f}` | P90 `{diff_stats['p90']:+.1f}` | Max `{diff_stats['max']:+.0f}` (Std `{diff_stats['std']:.2f}`)",
        "- **Diff Histogram**: " + " | ".join(f"`{k}`: {v}" for k, v in diff_hist.items()),
        "",
        "## 4. Top 10 Best Champion Games",
        "| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(top10_rows, start=1):
        d_str = f"{row['diff']:+d}" if row["diff"] is not None else "—"
        b_str = str(row["bc4_pieces"]) if row["bc4_pieces"] is not None else "—"
        lines.append(
            f"| {idx} | `{row['seed']}` | **{row['pieces']}** | {b_str} | {d_str} | {row['lines']} | {row['nds']} | {row['elapsed_sec']:.1f} |"
        )

    lines += [
        "",
        "## 5. Compute Throughput & Remaining Estimates",
        f"- **Total Wall Time**: `{total_wall_sec:.1f}s` (`{total_wall_sec/3600.0:.2f} hr`)",
        f"- **Throughput**: **`{games_per_hr:.1f} games/hr`** (`{wall_sec_per_game:.1f}s / game`)",
        "- **Remaining**: " + " | ".join(
            f"to `{m}`: {rem_est[str(m)]['remaining_games']} games (~{rem_est[str(m)]['est_hours']}h)"
            for m in MILESTONES
        ),
        "",
    ]

    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
