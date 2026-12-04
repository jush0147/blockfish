#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #92-GPU (ZERO-RETRAIN INFERENCE VALUE-SCALE CALIBRATION A/B!)"
echo "   Pure single-variable test of the Run #91 diagnostic finding:"
echo "     - Checkpoint: models/polaris771_hto_m5005_c48b4_u.pt (ALL-TIME BEST val_ce=0.7156, vmae=2.336)"
echo "     - Baseline s=1.00 (Run #88): within_std(V)=1.482 | 101..=105=183.60, 30001..=30005=184.00 (10s=183.80)"
echo "     - Champion        (s=1.00): within_std(V)=1.307 | 101..=105=180.80, 30001..=30005=184.60 (10s=182.70)"
echo "     - Test: --resid-scale 0.85 -> aligns within_std(V) to ~1.26 with ZERO retraining!"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris771_hto_m5005_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --resid-scale 0.85 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/2] 8-ply beam.rs paired A/B: 101..=105 (resid_scale=0.85 vs s=1.00 183.60 / Champion 180.80) ---"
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
echo "=== Colab Run #92-GPU COMPLETE ==="
