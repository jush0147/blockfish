#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #97-GPU (8-PLY PAIRED A/B: LOCAL K=10 VALUE MODEL — ALL-TIME BEST val_ce=0.7056!)"
echo "   Checkpoint: models/polaris771_hto_dagger1_k10_vw25_c48b4_u.pt"
echo "     - val_ce=0.7056 (-0.0192 vs Run #90 on same data! -0.0100 vs all-time best!)"
echo "     - K=10 vmae=1.377, vbias=-0.022, resid_std=1.886 (2.2x cleaner cross-state drift than Champion 4.110!)"
echo "   Locked 8-ply search: H=8, W=16, B=28, K=56, CVaR=25, alpha=80%, resid_scale=1.00"
echo "   Paired targets:"
echo "     - Champion        : 101..=105=180.80 | 30001..=30005=184.60 | 10-seed=182.70 (dev20=184.35)"
echo "     - Run #90 (full)  : 101..=105=183.60 | 30001..=30005=185.20 | 10-seed=184.40"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris771_hto_dagger1_k10_vw25_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --resid-scale 1.00 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/2] 8-ply beam.rs paired A/B: 101..=105 (K=10 vw=0.25) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [2/2] Fast GPU detected: completing full 10-seed A/B on 30001..=30005 ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30001
else
  echo "--- [2/2] T4 GPU detected: stopping cleanly after 101..=105 ---"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #97-GPU COMPLETE ==="
