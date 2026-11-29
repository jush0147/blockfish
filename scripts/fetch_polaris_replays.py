#!/usr/bin/env python3
"""
Polite Jstris 100L Cheese Race replay fetcher & reconstructor for research distillation.
- Strictly respects HTTP status codes and stops cleanly if blocked (403/429/CAPTCHA).
- Uses jstris-replay-reconstructor (pinned commit 35eb0f5) to decode & verify each replay.
- Outputs verified placements.json files into <out_dir>/<replay_id>/placements.json.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


HEADERS = {
    "User-Agent": "blockfish-research-reconstructor/1.0 (+https://github.com/jush0147/blockfish)",
    "Accept": "text/html,application/json,text/plain,*/*",
}


def polite_get(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        text = resp.read().decode("utf-8", errors="replace")
        low = text[:4096].lower()
        if "cf-browser-verification" in low or "just a moment" in low or "captcha" in low or "turnstile" in low:
            raise PermissionError(f"Anti-bot/CAPTCHA gate detected at {url}; stopping cleanly without bypass.")
        return text


def reconstruct_code(replay_code: str, out_subdir: Path, jrr_mod) -> tuple[bool, int]:
    decoded = jrr_mod.decode_replay_code(replay_code.strip())
    sim = jrr_mod.JstrisSimulator(decoded)
    sim.run()
    out_subdir.mkdir(parents=True, exist_ok=True)
    jrr_mod.export_all_json(decoded, sim, str(out_subdir))
    summary = json.loads((out_subdir / "summary.json").read_text())
    ver = summary.get("verification", {}).get("status", "")
    pls = json.loads((out_subdir / "placements.json").read_text())
    ok = (ver == "VERIFIED") and (len(pls) >= 120)
    if not ok:
        # Remove unverified placement file so trainer never consumes invalid games
        (out_subdir / "placements.json").unlink(missing_ok=True)
    return ok, len(pls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jrr-repo", required=True, help="Path to jstris-replay-reconstructor repo")
    ap.add_argument("--out-dir", required=True, help="Output directory for reconstructed replays")
    ap.add_argument("--user", default="Flawless_Polaris")
    ap.add_argument("--max-replays", type=int, default=300)
    ap.add_argument("--max-pieces", type=int, default=180)
    ap.add_argument("--delay", type=float, default=0.6)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.jrr_repo).resolve()))
    import jstris_replay as jrr

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always reconstruct the 2 built-in verified sample replays (162 & 167)
    for sample_name in ["sample_100l_cheese_replay.txt", "sample_100l_cheese_replay_2.txt"]:
        sp = Path(args.jrr_repo) / "data" / sample_name
        if sp.exists():
            sub = out_dir / sample_name.replace(".txt", "")
            if not (sub / "placements.json").exists():
                ok, pcs = reconstruct_code(sp.read_text(), sub, jrr)
                print(f"[builtin] {sample_name}: verified={ok} pcs={pcs}")

    # Collect replay IDs from public leaderboard pages (sorted by fewest blocks: display=5)
    replay_ids = []
    seen = set()
    page = 1
    while len(replay_ids) < args.max_replays and page <= 35:
        url = f"https://jstris.jezevec10.com/cheese?display=5&lines=100L&user={args.user}&page={page}"
        try:
            html = polite_get(url)
        except (urllib.error.HTTPError, urllib.error.URLError, PermissionError, RuntimeError) as e:
            print(f"[STOP] Could not fetch leaderboard page {page}: {e}")
            break
        ids = re.findall(r"/replay/(\d+)", html)
        new_ids = [rid for rid in ids if rid not in seen]
        if not new_ids:
            print(f"[INFO] No more replay links on page {page}.")
            break
        for rid in new_ids:
            seen.add(rid)
            replay_ids.append(rid)
        print(f"[page {page}] found {len(new_ids)} replays (total queued={len(replay_ids)})")
        page += 1
        time.sleep(args.delay)

    ok_cnt = 0
    skip_cnt = 0
    for idx, rid in enumerate(replay_ids[: args.max_replays], 1):
        sub = out_dir / f"jstris_{rid}"
        if (sub / "placements.json").exists():
            ok_cnt += 1
            continue
        data_url = f"https://jstris.jezevec10.com/replay/data?id={rid}&type=0"
        try:
            code = polite_get(data_url).strip()
        except (urllib.error.HTTPError, urllib.error.URLError, PermissionError, RuntimeError) as e:
            print(f"[STOP] Blocked/error fetching replay {rid}: {e}")
            break
        if len(code) < 50:
            skip_cnt += 1
            time.sleep(args.delay)
            continue
        try:
            ok, pcs = reconstruct_code(code, sub, jrr)
            if ok and pcs <= args.max_pieces:
                ok_cnt += 1
                if ok_cnt % 10 == 0 or pcs <= 170:
                    print(f"[{idx}/{len(replay_ids)}] replay {rid}: VERIFIED pcs={pcs} (kept={ok_cnt})")
            else:
                (sub / "placements.json").unlink(missing_ok=True)
                skip_cnt += 1
        except Exception as e:
            skip_cnt += 1
            if skip_cnt <= 5:
                print(f"[WARN] replay {rid} decode error: {e}")
        time.sleep(args.delay)

    print(f"=== Harvest complete: kept_verified={ok_cnt}, skipped={skip_cnt}, out_dir={out_dir} ===")


if __name__ == "__main__":
    main()
