#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #115-GPU (ZERO-RETRAIN SEARCH FIX: PIMC_K=112, ~10m)"
echo "   Model: UNCHANGED Champion (models/polaris195_m5005_resnet_c48b4_u.pt, fp16 --fast)"
echo "   Change: ONLY widen Stage-2A BC-4 linear pre-filter PIMC_K=56 -> 112"
echo "           (Run #114 showed +1.6% Polaris Elite Top-1 agree, -52% enc_h bias, +0.2% wall time!)"
echo "   Locked: H=8 W=16 B=28 CVaR=+25 alpha=80% PIMC_ENDGAME=0"
echo "   Eval: Paired lossless fp16 --fast on 30001..=30012 (n=12)"
echo "         vs Champion baseline: 183.92 (min=175, <=180: 5/12, <=178: 3/12, 0/12 top)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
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

echo "--- [1/1] Paired Legal 8-ply PIMC Eval with PIMC_K=112 on 30001..=30012 (n=12) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=112 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 12 30001 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #115-GPU COMPLETE ==="
