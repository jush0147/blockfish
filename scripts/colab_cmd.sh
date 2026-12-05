#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_GAMES=24
else
  N_GAMES=10
fi

echo "================================================================"
echo " Colab Run #108-GPU (COLLECT ON-POLICY BFSV0001 + SELF-PLAY WITH LOSSLESS fp16 --fast!)"
echo "   Model: Lossless Champion (models/polaris195_m5005_resnet_c48b4_u.pt, --fast --dtype fp16)"
echo "   Search: LOCKED H=8 W=16 B=28 K=56 CVaR=+25 alpha=80% + 44B dedup + LUT BC4Pre"
echo "   Collecting ${N_GAMES} fresh on-policy games (seeds 200101..=$((200100+N_GAMES))):"
echo "     - DUMP_SV_BIN=data/champ_sv_b02.bin (12 counterfactual 8-ply PIMC root values per move)"
echo "     - DUMP_COMPACT_JSON=data/champ_selfplay_b04.json (full replay-verifiable trajectories)"
echo "   Next step: CRN legal full-rollout calibration audit (does dV_8ply predict true dC_completion?)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 240); do
  [ -S "$SOCK" ] && break
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: resnet_eval_server exited prematurely!"
    exit 1
  fi
  sleep 0.5
done

mkdir -p data
OUT_SV=data/champ_sv_b02.bin
OUT_JSON=data/champ_selfplay_b04.json
echo "--- [1/2] Collecting ${N_GAMES} games (200101..=$((200100+N_GAMES))) -> $OUT_SV & $OUT_JSON ---"
DUMP_SV_BIN="$OUT_SV" DUMP_COMPACT_JSON="$OUT_JSON" \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 200101 2>&1

ls -lh "$OUT_SV" "$OUT_JSON"

echo "--- [2/2] Persisting $OUT_SV and $OUT_JSON to git ---"
git add -f "$OUT_SV" "$OUT_JSON"
if ! git diff --cached --quiet; then
  git commit -m "data(sv): persist ${N_GAMES} fp16 --fast Champion BFSV0001 + selfplay games (200101..=$((200100+N_GAMES))) from Run #108 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_SV $OUT_JSON" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #108-GPU COMPLETE ==="
