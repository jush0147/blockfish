#!/usr/bin/env python3
"""Aggregate, validate, deduplicate, and summarize Vanilla Upstream Blockfish Legal 100L results."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

UPSTREAM_COMMIT = "739953f9331b7648f269fc52cff5aae330108ccd"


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


def validate_record(rec: Dict[str, Any]) -> Tuple[bool, str]:
    if rec.get("schema_version") != "vanilla_blockfish_legal_v1":
        return False, f"unexpected schema_version={rec.get('schema_version')}"
    if rec.get("upstream_commit") != UPSTREAM_COMMIT:
        return False, f"upstream_commit mismatch: {rec.get('upstream_commit')}"
    sc = rec.get("search_config") or {}
    if sc.get("search_limit") != 50000 or sc.get("legal_preview") != 5:
        return False, f"unexpected search_config: {sc}"
    status = rec.get("status")
    completed = rec.get("completed_100l")
    ds_cleared = rec.get("ds_cleared", 0)
    if status == "completed" and (not completed or ds_cleared < 100):
        return False, f"invalid completed record: completed={completed}, ds={ds_cleared}"
    if status == "topout" and (completed or ds_cleared >= 100):
        return False, f"invalid topout record: completed={completed}, ds={ds_cleared}"
    return True, ""


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    completed = [r for r in records if r["status"] == "completed"]
    topouts = [r for r in records if r["status"] == "topout"]
    pcs = sorted(r["pieces"] for r in completed)
    times = [r["elapsed_sec"] for r in records]
    avg_move_ms = [r["diagnostics"]["avg_move_ms"] for r in records if r.get("diagnostics")]
    p95_move_ms = [r["diagnostics"]["p95_move_ms"] for r in records if r.get("diagnostics")]

    thresholds = {}
    for t in [180, 175, 170, 168, 165, 162, 161]:
        cnt = sum(1 for p in pcs if p <= t)
        thresholds[f"le_{t}"] = {
            "count": cnt,
            "rate_completed": round(cnt / len(pcs), 6) if pcs else 0.0,
            "rate_total": round(cnt / total, 6) if total else 0.0,
        }

    top10 = sorted(completed, key=lambda r: (r["pieces"], r["seed"]))[:10]
    return {
        "total_games": total,
        "completed_100l": len(completed),
        "topouts": len(topouts),
        "completion_rate": round(len(completed) / total, 6) if total else 0.0,
        "topout_rate": round(len(topouts) / total, 6) if total else 0.0,
        "mean_pieces": round(statistics.mean(pcs), 4) if pcs else None,
        "median_pieces": percentile(pcs, 50),
        "std_pieces": round(statistics.stdev(pcs), 4) if len(pcs) > 1 else 0.0,
        "min_pieces": pcs[0] if pcs else None,
        "max_pieces": pcs[-1] if pcs else None,
        "p1_pieces": percentile(pcs, 1),
        "p5_pieces": percentile(pcs, 5),
        "p10_pieces": percentile(pcs, 10),
        "thresholds": thresholds,
        "mean_game_sec": round(statistics.mean(times), 3) if times else None,
        "mean_move_ms": round(statistics.mean(avg_move_ms), 3) if avg_move_ms else None,
        "mean_p95_move_ms": round(statistics.mean(p95_move_ms), 3) if p95_move_ms else None,
        "top10_seeds": [
            {
                "seed": r["seed"],
                "pieces": r["pieces"],
                "lines_cleared": r["lines_cleared"],
                "ds_cleared": r["ds_cleared"],
                "elapsed_sec": round(r["elapsed_sec"], 2),
                "avg_move_ms": round(r["diagnostics"]["avg_move_ms"], 2),
            }
            for r in top10
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", action="append", default=[])
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-merged-jsonl", required=True)
    parser.add_argument("--seed-range", help="Optional start:end (inclusive)")
    args = parser.parse_args()

    jsonl_files: List[Path] = []
    manifest_files: List[Path] = []
    for d in args.input_dir:
        p = Path(d)
        if p.exists():
            jsonl_files.extend(sorted(p.rglob("*.jsonl")))
            manifest_files.extend(sorted(p.rglob("*manifest*.json")))

    by_seed: Dict[int, Dict[str, Any]] = {}
    raw_records = 0
    dups = 0
    invalid = 0
    for fp in sorted(set(jsonl_files)):
        for line in fp.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            raw_records += 1
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                invalid += 1
                continue
            ok, reason = validate_record(rec)
            if not ok:
                invalid += 1
                print(f"WARN: invalid record {fp}: {reason}", file=sys.stderr)
                continue
            seed = int(rec["seed"])
            if seed in by_seed:
                dups += 1
            else:
                by_seed[seed] = rec

    unique = [by_seed[s] for s in sorted(by_seed.keys())]
    missing = set()
    for mf in sorted(set(manifest_files)):
        try:
            for s in json.loads(mf.read_text(encoding="utf-8")).get("missing_seeds", []):
                if int(s) not in by_seed:
                    missing.add(int(s))
        except Exception:
            pass
    if args.seed_range:
        s0, s1 = [int(x) for x in args.seed_range.split(":")]
        for s in range(s0, s1 + 1):
            if s not in by_seed:
                missing.add(s)

    stats = summarize_records(unique)
    summary = {
        "schema_version": "vanilla_blockfish_summary_v1",
        "upstream_commit": UPSTREAM_COMMIT,
        "raw_records": raw_records,
        "unique_valid_records": len(unique),
        "duplicates_removed": dups,
        "invalid_records": invalid,
        "missing_seeds": sorted(missing),
        "overall": stats,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with Path(args.out_merged_jsonl).open("w", encoding="utf-8") as f:
        for r in unique:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    md = [
        "# Vanilla Upstream Blockfish Legal 100L Baseline Summary",
        "",
        f"- **Upstream Commit**: `blockfish/blockfish @ {UPSTREAM_COMMIT}`",
        "- **Config**: `50/5,10,10,10` (B* search, `search_limit=50,000`, `eval.rs` default weights, Legal `p=5`)",
        f"- **Valid Unique Seeds**: {stats['total_games']} | **Completed 100L**: {stats['completed_100l']} ({stats['completion_rate']*100:.2f}%) | **Topouts**: {stats['topouts']} ({stats['topout_rate']*100:.2f}%)",
        f"- **Mean**: {stats['mean_pieces']} | **Median**: {stats['median_pieces']} | **Std**: {stats['std_pieces']} | **Min (PB)**: {stats['min_pieces']} | **Max**: {stats['max_pieces']}",
        f"- **P1 / P5 / P10**: {stats['p1_pieces']} / {stats['p5_pieces']} / {stats['p10_pieces']}",
        f"- **Timing**: Mean Game = {stats['mean_game_sec']}s | Mean Move = {stats['mean_move_ms']}ms | Mean P95 Move = {stats['mean_p95_move_ms']}ms",
        "",
        "## Top 10 Seeds",
        "| Rank | Seed | Pieces | Lines | DS | Time (s) | Avg Move (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(stats["top10_seeds"], start=1):
        md.append(
            f"| {rank} | `{r['seed']}` | **{r['pieces']}** | {r['lines_cleared']} | {r['ds_cleared']} | {r['elapsed_sec']} | {r['avg_move_ms']} |"
        )
    if missing:
        md.append(f"\n**Missing seeds ({len(missing)})**: `{','.join(str(x) for x in sorted(missing))}`")

    md_text = "\n".join(md) + "\n"
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
