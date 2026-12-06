#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "================================================================"
echo " Champion Mass Legal 100L Simulation — Calib (101..=105) + Milestone 1 (100001..=100100)"
echo "   Model:    models/polaris195_m5005_resnet_c48b4_u.pt (SHA-256 verified, fp16 --fast)"
echo "   Config:   H=8 W=16 B=28 K=56 CVaR=25 alpha=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0"
echo "   Baseline: BC-4 bc4-mass-legal-m5005 (commit 939cb506, official seeds 100001..=105000)"
echo "   Checkpoints: 4 x 25-game resumable chunks (untracked live files -> atomic merge)"
echo "   Output:   results/champ_mass_legal/{games.jsonl,trajectories/,pb_replays/,manifests/,summary.*}"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/4] Ensuring BC-4 baseline JSONL is cached locally ---"
mkdir -p data/bc4_m5005 results/champ_mass_legal/trajectories results/champ_mass_legal/pb_replays results/champ_mass_legal/manifests
BC4_JSONL="data/bc4_m5005/bc4_mass_legal_m5005_merged.jsonl"
if [ ! -s "$BC4_JSONL" ]; then
  curl -fsSL "https://github.com/jush0147/blockfish/releases/download/bc4-mass-legal-m5005/bc4_mass_legal_m5005_merged.jsonl" \
    -o "$BC4_JSONL"
fi
echo "  BC-4 baseline lines: $(wc -l < "$BC4_JSONL")"

# Auto-recover any records from existing local trajectories (e.g., if a prior run saved traj_*.jsonl.gz before exiting)
OUT_JSONL="results/champ_mass_legal/games.jsonl"
TRAJ_DIR="results/champ_mass_legal/trajectories"
python3 - "$OUT_JSONL" "$TRAJ_DIR" <<'PY'
import glob, gzip, json, os, sys

games_path, traj_dir = sys.argv[1:3]
games_by_seed = {}
if os.path.exists(games_path):
    with open(games_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            games_by_seed[int(d["seed"])] = line

recovered = 0
for p in sorted(glob.glob(os.path.join(traj_dir, "traj_*.jsonl.gz"))):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rec = d.get("record")
            if rec and int(rec["seed"]) not in games_by_seed:
                games_by_seed[int(rec["seed"])] = json.dumps(rec, separators=(",", ":"))
                recovered += 1
for p in sorted(glob.glob(os.path.join(traj_dir, "traj_*.jsonl"))):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rec = d.get("record")
            if rec and int(rec["seed"]) not in games_by_seed:
                games_by_seed[int(rec["seed"])] = json.dumps(rec, separators=(",", ":"))
                recovered += 1

if recovered > 0:
    tmp_g = games_path + ".tmp"
    with open(tmp_g, "w", encoding="utf-8") as f:
        for s in sorted(games_by_seed.keys()):
            f.write(games_by_seed[s] + "\n")
    os.replace(tmp_g, games_path)
    print(f"  Auto-recovered {recovered} game records from existing trajectories -> {len(games_by_seed)} total in games.jsonl")
PY

echo "--- [1/4] Building champ_mass_legal and bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example champ_mass_legal --example bench_legal

CKPT="models/polaris195_m5005_resnet_c48b4_u.pt"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 300); do
  [ -S "$SOCK" ] && break
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: resnet_eval_server exited prematurely!"
    exit 1
  fi
  sleep 0.5
done

# ------------------------------------------------------------------------------
# [2/4] Calibration Gate on 101..=105 (skipped once verified)
# ------------------------------------------------------------------------------
CALIB_VERIFIED="results/champ_mass_legal/calib_101_105_verified.json"
if [ ! -s "$CALIB_VERIFIED" ]; then
  echo "--- [2/4] Running 101..=105 Calibration Gate (bench_legal vs champ_mass_legal) ---"
  BENCH_LOG="/tmp/calib_bench_101_105.log"
  CHAMP_CALIB_JSONL="/tmp/calib_champ_101_105.jsonl"
  CHAMP_CALIB_TRAJ="/tmp/calib_champ_101_105_traj.jsonl"
  rm -f "$BENCH_LOG" "$CHAMP_CALIB_JSONL" "$CHAMP_CALIB_TRAJ"

  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
    PIMC_ENDGAME=0 PIMC_NESTED_G=0 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101 2>&1 | tee "$BENCH_LOG"

  ./target/release/examples/champ_mass_legal \
    --seed-start 101 --seed-end 105 --resnet-sock "$SOCK" \
    --output "$CHAMP_CALIB_JSONL" --trajectories "$CHAMP_CALIB_TRAJ" \
    --batch-id "calib-101-105" --git-commit "$GIT_SHA" --threads 5 2>&1

  python3 - "$BENCH_LOG" "$CHAMP_CALIB_JSONL" "$CHAMP_CALIB_TRAJ" "$CALIB_VERIFIED" <<'PY'
import json, re, sys
bench_log, champ_jsonl, champ_traj, out_path = sys.argv[1:5]
bench = {}
pat = re.compile(r"\[seed\s+(\d+)\]\s+pcs=\s*(\d+)\s+nds=\s*(\d+)")
with open(bench_log, "r", encoding="utf-8") as f:
    for line in f:
        m = pat.search(line)
        if m:
            bench[int(m.group(1))] = {"pieces": int(m.group(2)), "nds": int(m.group(3))}
champ = {}
with open(champ_jsonl, "r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        champ[int(d["seed"])] = {"pieces": int(d["pieces"]), "nds": int(d["diagnostics"]["nds"]), "completed_100l": bool(d["completed_100l"])}
traj_seeds = {int(json.loads(l)["record"]["seed"]) for l in open(champ_traj, encoding="utf-8") if l.strip()}
rows, mismatches = [], []
for s in range(101, 106):
    b, c = bench[s], champ[s]
    ok = (b["pieces"] == c["pieces"] and b["nds"] == c["nds"] and c["completed_100l"] and s in traj_seeds)
    rows.append({"seed": s, "bench_pieces": b["pieces"], "champ_pieces": c["pieces"], "bench_nds": b["nds"], "champ_nds": c["nds"], "exact_match": ok})
    if not ok:
        mismatches.append(s)
if mismatches:
    print(f"FATAL: Calibration mismatch on seeds {mismatches}!")
    sys.exit(1)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"status": "PASSED_EXACT_5_OF_5", "seeds": rows}, f, indent=2)
print("CALIBRATION_101_105_PASSED: 5/5 EXACT MATCH")
PY
  rm -f "$BENCH_LOG" "$CHAMP_CALIB_JSONL" "$CHAMP_CALIB_TRAJ"
  git add "$CALIB_VERIFIED"
  if ! git diff --cached --quiet; then
    git commit -m "sim(champ-m5005): verify 101..=105 calibration parity (5/5 exact match) [skip ci]"
    git pull --rebase && git push || true
  fi
else
  echo "--- [2/4] Calibration 101..=105 already verified ($CALIB_VERIFIED) — skipping ---"
fi

# ------------------------------------------------------------------------------
# [3/4] Official 100 Games (100001..=100100) in 4 x 25-game Resumable Checkpoints
# Live outputs write to UNTRACKED /tmp/ files so git heartbeat never unlinks open FDs!
# ------------------------------------------------------------------------------
echo "--- [3/4] Running resumable 25-game checkpoints (100001..=100100) ---"
DONE_FILE="/tmp/champ_verified_done_seeds.txt"

CHUNKS=(
  "100001 100025 b001_001_025"
  "100026 100050 b001_026_050"
  "100051 100075 b001_051_075"
  "100076 100100 b001_076_100"
)

for entry in "${CHUNKS[@]}"; do
  read -r S0 S1 BID <<< "$entry"
  TMP_GAMES="/tmp/champ_chunk_${S0}_${S1}_games.jsonl"
  TMP_TRAJ="/tmp/champ_chunk_${S0}_${S1}_traj.jsonl"
  GZ_TRAJ="${TRAJ_DIR}/traj_${S0}_${S1}.jsonl.gz"
  MANIFEST="results/champ_mass_legal/manifests/${BID}.json"
  rm -f "$TMP_GAMES" "$TMP_TRAJ"

  # Compute exact verified intersection: seeds(games.jsonl) ∩ seeds(all saved trajectories)
  python3 - "$OUT_JSONL" "$TRAJ_DIR" "$DONE_FILE" <<'PY'
import glob, gzip, json, os, sys

games_path, traj_dir, done_out = sys.argv[1:4]
game_seeds = set()
if os.path.exists(games_path):
    with open(games_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                game_seeds.add(int(json.loads(line)["seed"]))
            except Exception:
                pass

traj_seeds = set()
for p in sorted(glob.glob(os.path.join(traj_dir, "traj_*.jsonl"))):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                traj_seeds.add(int(json.loads(line)["record"]["seed"]))
            except Exception:
                pass
for p in sorted(glob.glob(os.path.join(traj_dir, "traj_*.jsonl.gz"))):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                traj_seeds.add(int(json.loads(line)["record"]["seed"]))
            except Exception:
                pass

verified = sorted(game_seeds & traj_seeds)
orphan_games = sorted(game_seeds - traj_seeds)
if orphan_games:
    print(f"WARN: {len(orphan_games)} seeds in games.jsonl lacked trajectories (will be re-run): {orphan_games[:10]}")
with open(done_out, "w", encoding="utf-8") as f:
    for s in verified:
        f.write(f"{s}\n")
print(f"  Verified resume intersection: games={len(game_seeds)} traj={len(traj_seeds)} both={len(verified)}")
PY

  echo ""
  echo ">>> Checkpoint ${BID}: seeds ${S0}..=${S1} (untracked live files -> atomic merge) <<<"
  ./target/release/examples/champ_mass_legal \
    --seed-start "$S0" \
    --seed-end "$S1" \
    --resume \
    --done-seeds-file "$DONE_FILE" \
    --resnet-sock "$SOCK" \
    --output "$TMP_GAMES" \
    --trajectories "$TMP_TRAJ" \
    --manifest "$MANIFEST" \
    --replay-dir results/champ_mass_legal/pb_replays \
    --replay-threshold 170 \
    --batch-id "$BID" \
    --git-commit "$GIT_SHA" \
    --threads "$NCORES" 2>&1

  # Atomically merge untracked TMP_GAMES & TMP_TRAJ into tracked OUT_JSONL & GZ_TRAJ and verify 1:1 parity
  python3 - "$OUT_JSONL" "$TMP_GAMES" "$TMP_TRAJ" "$GZ_TRAJ" "$S0" "$S1" <<'PY'
import gzip, json, os, sys

games_path, tmp_games, tmp_traj, gz_traj, s0, s1 = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
)

# 1. Merge & deduplicate trajectories for this chunk into gz_traj
traj_by_seed = {}
if os.path.exists(gz_traj):
    with gzip.open(gz_traj, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            traj_by_seed[int(d["record"]["seed"])] = line
if os.path.exists(tmp_traj):
    with open(tmp_traj, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            traj_by_seed[int(d["record"]["seed"])] = line
if traj_by_seed:
    tmp_gz = gz_traj + ".tmp"
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as f:
        for s in sorted(traj_by_seed.keys()):
            f.write(traj_by_seed[s] + "\n")
    os.replace(tmp_gz, gz_traj)

# 2. Merge & deduplicate games.jsonl (existing tracked + new tmp_games)
games_by_seed = {}
if os.path.exists(games_path):
    with open(games_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            games_by_seed[int(d["seed"])] = line
if os.path.exists(tmp_games):
    with open(tmp_games, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            games_by_seed[int(d["seed"])] = line
if games_by_seed:
    tmp_g = games_path + ".tmp"
    with open(tmp_g, "w", encoding="utf-8") as f:
        for s in sorted(games_by_seed.keys()):
            f.write(games_by_seed[s] + "\n")
    os.replace(tmp_g, games_path)

# 3. Verify exact 1:1 seed parity for this chunk [s0..=s1]
chunk_game_seeds = {s for s in games_by_seed if s0 <= s <= s1}
chunk_traj_seeds = {s for s in traj_by_seed if s0 <= s <= s1}
assert chunk_game_seeds == chunk_traj_seeds, (
    f"Seed mismatch in [{s0}..={s1}]: games-traj={chunk_game_seeds - chunk_traj_seeds}, "
    f"traj-games={chunk_traj_seeds - chunk_game_seeds}"
)
print(f"  Chunk [{s0}..={s1}] parity OK: {len(chunk_game_seeds)} games == {len(chunk_traj_seeds)} compressed trajectories")
PY
  rm -f "$TMP_GAMES" "$TMP_TRAJ"

  python3 scripts/champ_mass_legal_report.py \
    --champ-jsonl "$OUT_JSONL" \
    --bc4-jsonl "$BC4_JSONL" \
    --manifests-dir results/champ_mass_legal/manifests \
    --out-json results/champ_mass_legal/summary.json \
    --out-md results/champ_mass_legal/summary.md

  git add results/champ_mass_legal/
  if ! git diff --cached --quiet; then
    DONE_N=$(wc -l < "$OUT_JSONL" 2>/dev/null || echo 0)
    git commit -m "sim(champ-m5005): checkpoint ${BID} (verified unique=${DONE_N}) [skip ci]"
    git pull --rebase && git push && echo "GIT_PUSH_OK: ${BID}" || echo "GIT_PUSH_DEFERRED: ${BID}"
  fi
done

echo "--- [4/4] Shutting down resnet_eval_server ---"
python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Champion Mass Legal Milestone 1 (100001..=100100) COMPLETE ==="
