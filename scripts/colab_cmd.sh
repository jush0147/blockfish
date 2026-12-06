#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "================================================================"
echo " Champion Mass Legal 100L Simulation — Milestone 2 (100101..=100500, target N=500)"
echo "   Model:    models/polaris195_m5005_resnet_c48b4_u.pt (SHA-256 verified, fp16 --fast)"
echo "   Config:   H=8 W=16 B=28 K=56 CVaR=25 alpha=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0"
echo "   Baseline: BC-4 bc4-mass-legal-m5005 (commit 939cb506, official seeds 100001..=105000)"
echo "   Checkpoints: 16 x 25-game resumable chunks (untracked live files -> atomic merge)"
echo "   Output:   results/champ_mass_legal/{games.jsonl,trajectories/,pb_replays/,manifests/,summary.*}"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Ensuring BC-4 baseline JSONL is cached locally ---"
mkdir -p data/bc4_m5005 results/champ_mass_legal/trajectories results/champ_mass_legal/pb_replays results/champ_mass_legal/manifests
BC4_JSONL="data/bc4_m5005/bc4_mass_legal_m5005_merged.jsonl"
if [ ! -s "$BC4_JSONL" ]; then
  curl -fsSL "https://github.com/jush0147/blockfish/releases/download/bc4-mass-legal-m5005/bc4_mass_legal_m5005_merged.jsonl" \
    -o "$BC4_JSONL"
fi
echo "  BC-4 baseline lines: $(wc -l < "$BC4_JSONL")"

# Auto-recover any records from existing local trajectories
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

echo "--- [1/3] Building champ_mass_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example champ_mass_legal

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

echo "--- [2/3] Running Milestone 2 resumable 25-game checkpoints (100101..=100500) ---"
DONE_FILE="/tmp/champ_verified_done_seeds.txt"

for S0 in $(seq 100101 25 100476); do
  S1=$((S0 + 24))
  OFF0=$(printf "%03d" $((S0 - 100000)))
  OFF1=$(printf "%03d" $((S1 - 100000)))
  BID="b002_${OFF0}_${OFF1}"
  TMP_GAMES="/tmp/champ_chunk_${S0}_${S1}_games.jsonl"
  TMP_TRAJ="/tmp/champ_chunk_${S0}_${S1}_traj.jsonl"
  GZ_TRAJ="${TRAJ_DIR}/traj_${S0}_${S1}.jsonl.gz"
  MANIFEST="results/champ_mass_legal/manifests/${BID}.json"
  rm -f "$TMP_GAMES" "$TMP_TRAJ"

  # Compute exact verified intersection and check if chunk is already complete
  PENDING=$(python3 - "$OUT_JSONL" "$TRAJ_DIR" "$DONE_FILE" "$S0" "$S1" <<'PY'
import glob, gzip, json, os, sys

games_path, traj_dir, done_out, s0, s1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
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
verified_set = set(verified)
with open(done_out, "w", encoding="utf-8") as f:
    for s in verified:
        f.write(f"{s}\n")
pending = sum(1 for s in range(s0, s1 + 1) if s not in verified_set)
print(pending)
PY
)

  if [ "$PENDING" -eq 0 ]; then
    echo ">>> Checkpoint ${BID} (${S0}..=${S1}): already 25/25 verified — skipping <<<"
    continue
  fi

  echo ""
  echo ">>> Checkpoint ${BID}: seeds ${S0}..=${S1} (pending=${PENDING}, untracked live files -> atomic merge) <<<"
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

  python3 - "$OUT_JSONL" "$TMP_GAMES" "$TMP_TRAJ" "$GZ_TRAJ" "$S0" "$S1" <<'PY'
import gzip, json, os, sys

games_path, tmp_games, tmp_traj, gz_traj, s0, s1 = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
)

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
    PB_CUR=$(python3 -c "import json; d=json.load(open('results/champ_mass_legal/summary.json')); print(int(d['champion_stats']['min']))")
    git commit -m "sim(champ-m5005): checkpoint ${BID} (N=${DONE_N}/500, PB=${PB_CUR}) [skip ci]"
    git pull --rebase && git push && echo "GIT_PUSH_OK: ${BID}" || echo "GIT_PUSH_DEFERRED: ${BID}"
  fi
done

echo "--- [3/3] Shutting down resnet_eval_server ---"
python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Champion Mass Legal Milestone 2 (100101..=100500, N=500) COMPLETE ==="
