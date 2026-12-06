#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "================================================================"
echo " Champion Mass Legal 100L Simulation — Milestone 1 (100001..=100100)"
echo "   Model:    models/polaris195_m5005_resnet_c48b4_u.pt (SHA-256 verified, fp16 --fast)"
echo "   Config:   H=8 W=16 B=28 K=56 CVaR=25 alpha=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0"
echo "   Baseline: BC-4 bc4-mass-legal-m5005 (commit 939cb506, official seeds 100001..=105000)"
echo "   Checkpoints: 4 x 25-game resumable chunks -> git push every 25 games"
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

echo "--- [2/3] Running resumable 25-game checkpoints (100001..=100100) ---"
OUT_JSONL="results/champ_mass_legal/games.jsonl"
CHUNKS=(
  "100001 100025 b001_001_025"
  "100026 100050 b001_026_050"
  "100051 100075 b001_051_075"
  "100076 100100 b001_076_100"
)

for entry in "${CHUNKS[@]}"; do
  read -r S0 S1 BID <<< "$entry"
  TMP_TRAJ="/tmp/champ_traj_${S0}_${S1}.jsonl"
  GZ_TRAJ="results/champ_mass_legal/trajectories/traj_${S0}_${S1}.jsonl.gz"
  MANIFEST="results/champ_mass_legal/manifests/${BID}.json"
  rm -f "$TMP_TRAJ"

  echo ""
  echo ">>> Checkpoint ${BID}: seeds ${S0}..=${S1} (resume enabled) <<<"
  ./target/release/examples/champ_mass_legal \
    --seed-start "$S0" \
    --seed-end "$S1" \
    --resume \
    --resnet-sock "$SOCK" \
    --output "$OUT_JSONL" \
    --trajectories "$TMP_TRAJ" \
    --manifest "$MANIFEST" \
    --replay-dir results/champ_mass_legal/pb_replays \
    --replay-threshold 170 \
    --batch-id "$BID" \
    --git-commit "$GIT_SHA" \
    --threads "$NCORES" 2>&1

  if [ -s "$TMP_TRAJ" ]; then
    gzip -c "$TMP_TRAJ" >> "$GZ_TRAJ"
    rm -f "$TMP_TRAJ"
  fi

  python3 scripts/champ_mass_legal_report.py \
    --champ-jsonl "$OUT_JSONL" \
    --bc4-jsonl "$BC4_JSONL" \
    --manifests-dir results/champ_mass_legal/manifests \
    --out-json results/champ_mass_legal/summary.json \
    --out-md results/champ_mass_legal/summary.md

  git add results/champ_mass_legal/
  if ! git diff --cached --quiet; then
    DONE_N=$(wc -l < "$OUT_JSONL" 2>/dev/null || echo 0)
    git commit -m "sim(champ-m5005): checkpoint ${BID} (cumulative lines=${DONE_N}) [skip ci]"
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
echo "=== Champion Mass Legal Milestone 1 (100001..=100100) COMPLETE ==="
