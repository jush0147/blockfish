#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #114-GPU (POLARIS ELITE 8-PLY PIMC DISAGREEMENT DIAGNOSIS, ~7m)"
echo "   Model: UNCHANGED Champion (models/polaris195_m5005_resnet_c48b4_u.pt, fp16 --fast)"
echo "   Dataset: 300 Polaris Elite (<=175 pcs) unbiased Mid+Late states (rem_g 15..=67)"
echo "   Zero-retrain 3-way ablation on identical 300 states:"
echo "     1. Champion Locked  : alpha=80%, K=56, B=28, H=8, W=16, CVaR=+25"
echo "     2. Pure ResNet Leaf : alpha=100%, K=56, B=28, H=8, W=16, CVaR=+25"
echo "     3. 2x Wider PreFilt : alpha=80%, K=112, B=28, H=8, W=16, CVaR=+25"
echo "   Goal: Measure Top-1 agree, rank, enc_h / nar / pol_ds vs ai_0 bias"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building polaris_stage1_diag ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --example polaris_stage1_diag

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

echo "--- [1/3] Champion Locked (alpha=80%, K=56) ---"
MAX_STATES=300 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_W=16 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/polaris_stage1_diag 2>&1

echo "--- [2/3] Pure ResNet Leaf (alpha=100%, K=56) ---"
MAX_STATES=300 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=100 PIMC_CVAR=25 PIMC_H=8 PIMC_W=16 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/polaris_stage1_diag 2>&1

echo "--- [3/3] 2x Wider Stage-2A BC-4 Pre-filter (alpha=80%, K=112) ---"
MAX_STATES=300 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_W=16 PIMC_B=28 PIMC_K=112 \
  ./target/release/examples/polaris_stage1_diag 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #114-GPU COMPLETE ==="
