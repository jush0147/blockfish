#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_GAMES=12
else
  N_GAMES=6
fi

echo "================================================================"
echo " Colab Run #106-GPU (RISK-SEEKING PIMC A/B: CVaR=0 & CVaR=-50 vs CVaR=+25!)"
echo "   Model: Lossless Champion (models/polaris195_m5005_resnet_c48b4_u.pt, --fast --dtype fp16)"
echo "   Search: LOCKED H=8 W=16 B=28 K=56 alpha=80% + 44B dedup + LUT BC4Pre (74.7 games/hr!)"
echo "   Paired Baseline CVaR=+25 (Run #103, 30001..=30012):"
echo "     mean=183.92 | min=175 | <=180: 5/12 (41.7%) | <=175: 1/12 | max=191 | topout=0/12"
echo "   Testing ONLY PIMC_CVAR:"
echo "     - Wave 1: PIMC_CVAR=0   (100% mean, risk-neutral) on 30001..=$((30000+N_GAMES))"
echo "     - Wave 2: PIMC_CVAR=-50 (50% mean + 50% best-25%, risk-seeking) on 30001..=$((30000+N_GAMES))"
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

echo "--- [1/2] Wave 1: PIMC_CVAR=0 (risk-neutral, 30001..=$((30000+N_GAMES))) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=0 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 30001 2>&1

echo "--- [2/2] Wave 2: PIMC_CVAR=-50 (risk-seeking: 50% mean + 50% best-25%, 30001..=$((30000+N_GAMES))) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=-50 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 30001 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #106-GPU COMPLETE ==="
