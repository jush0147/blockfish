"""Check the two historical ledgers and play the five recorded input streams."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
ARMS = ("learned-robust", "s113-record")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources():
    index = read(EVIDENCE / "source-s113.json")
    files = dict(index["compiled_inputs_and_manifests"])
    for name, info in index["packaging_only"].items():
        files[name] = info["packaged_sha256"]
    for name, digest in files.items():
        check(sha(ROOT / "policies/s113" / name) == digest, name)
    build = read(ROOT / "provenance/s113-build.json")
    check(sha(ROOT / "provenance/s113-orders.patch") == build["research/s113-orders.patch"], "patch")
    check(sha(EVIDENCE / "S113_PROTOCOL.md") == build["research/S113_PROTOCOL.md"], "protocol")


def verify_ledger():
    with (EVIDENCE / "s113-games.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    ledger = {(int(r["seed"]), r["policy"]): r for r in rows}
    check(len(ledger) == len(rows) == 384, "expected 192 distinct pairs")
    for stage, seeds in enumerate((range(10413000, 10413064), range(10413064, 10413192))):
        summary = read(EVIDENCE / f"s113-stage-{stage}.json")
        check(summary["pairs"] == len(seeds), "seed count")
        for i, arm in enumerate(ARMS):
            games = [ledger[seed, arm] for seed in seeds]
            check(all(g["status"] == "complete" and int(g["garbage"]) == 100 for g in games), arm)
            check(summary["complete"][i] == len(games), "completion count")
            scores = [int(g["locks"]) for g in games]
            check(list(min(zip(scores, seeds))) == summary["minima"][i], "minimum")
            check(sum(scores) / len(scores) == summary["means"][i], "mean")
            costs = [float(g["cpu_seconds"]) for g in games]
            check(math.isclose(sum(costs), summary["cpu"][i], abs_tol=1e-7), "CPU total")
            used = 0.0
            paid = 0
            for cost in costs:
                if used + cost > min(summary["cpu"]) + 1e-7:
                    break
                used += cost
                paid += 1
            prefix = summary["cpu_prefix"][i]
            check(paid == prefix["starts"] == prefix["complete"], "CPU prefix")
            check(math.isclose(used, prefix["cpu"], abs_tol=1e-7), "prefix CPU")
            for j, threshold in enumerate((161, 175, 180)):
                hits = sum(n <= threshold for n in scores)
                check(hits == summary["tails"][str(threshold)]["hits"][i], "threshold hits")
                check(sum(n <= threshold for n in scores[:paid]) == prefix["hits"][j], "paid hits")
        print(f"Stage {stage}: {len(seeds)} pairs, minima {summary['minima']}, CPU {summary['cpu']}")
    return ledger


def verify_replays(engine, ledger):
    records = sorted((ROOT / "replays").glob("*.json"))
    check(len(records) == 5, "replay count")
    for path in records:
        receipt = read(EVIDENCE / path.name)
        trace = read(path)
        seed, pieces = receipt["seed"], receipt["pieces"]
        check(sha(path) == receipt["trace_sha256"], path.name)
        check(trace["seed"] == seed and len(trace["inputs"]) == pieces, path.name)
        check((trace["garbage_min"], trace["garbage_max"], trace["move_ms"]) == (3, 9, None), path.name)
        check(trace["ai_config"] == receipt["ai_config"], path.name)
        check(sum(s["generated_nodes"] for s in trace["search"]) == receipt["nodes"], path.name)
        if path.stem != "frozen-176":
            row = ledger[seed, receipt["arm"]]
            check(int(row["locks"]) == pieces and float(row["cpu_seconds"]) == receipt["cpu"], path.name)
        output = subprocess.check_output([engine, "--replay-file", path], text=True).strip()
        check(output == receipt["proof"] == f"Verified {pieces} pieces, 100 garbage rows, seed {seed}", path.name)
        print(f"{path.name}: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path, help="path to a built blockfish-race")
    args = parser.parse_args()
    verify_sources()
    verify_replays(args.engine.resolve(), verify_ledger())
