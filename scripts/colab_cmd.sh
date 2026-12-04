#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
  N_GAMES=12
else
  N_GAMES=5
fi

echo "================================================================"
echo " Colab Run #103-GPU (STEP 3A: 44B CROSS-WORLD DEDUP + B=20 K=40 PAIRED A/B!)"
echo "   Run #102 baseline (12 games, 30001..=30012, --fast fp16 + LUT BC4Pre):"
echo "     - mean=183.92 (0/12 topout) | Wall=596.3s (49.7s/game = 72.4 games/hr, 1.88x)"
echo "   Wave 1: 100% lossless cross-world 44B dedup @ B=28 K=56 (30001..=$((30000+N_GAMES)))"
echo "   Wave 2 (L4): Paired width test B=20 K=40 + 44B dedup (30001..=30012 -> target 110+ games/hr!)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock

shutdown_server() {
  python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
}

start_fast_server() {
  rm -f "$SOCK"
  python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast --profile &
  SRV_PID=$!
  for _ in $(seq 1 240); do
    [ -S "$SOCK" ] && return 0
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "ERROR: resnet_eval_server exited prematurely!"
      return 1
    fi
    sleep 0.5
  done
  echo "ERROR: timed out waiting for $SOCK"
  return 1
}

echo "--- [1/2] Wave 1: Lossless 44B Dedup @ B=28 K=56 (30001..=$((30000+N_GAMES))) ---"
start_fast_server
PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 30001 2>&1
shutdown_server
wait "$SRV_PID" 2>/dev/null || true

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [2/2] Wave 2: Paired Width Test B=20 K=40 + 44B Dedup (30001..=30012) ---"
  start_fast_server
  PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=20 PIMC_K=40 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 12 30001 2>&1
  shutdown_server
  wait "$SRV_PID" 2>/dev/null || true
else
  echo "--- [2/2] T4 GPU detected: skipping Wave 2 to stay within timeout ---"
fi

echo "=== Colab Run #103-GPU COMPLETE ==="
