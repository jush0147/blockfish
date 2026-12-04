#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #98-GPU (SINGLE-VAR A/B: RESNET_ROOT_PROPOSE=6 @ H=8!)"
echo "   Pure single-variable isolation vs Run #97 (RESNET_ROOT_PROPOSE=0):"
echo "     - Checkpoint: models/polaris771_hto_dagger1_k10_vw25_c48b4_u.pt (val_ce=0.7056)"
echo "     - Search: LOCKED H=8, W=16, B=28, K=56, CVaR=25, alpha=80%, resid_scale=1.00"
echo "     - ONLY change: RESNET_ROOT_PROPOSE=0 -> 6 (rescues top-6 ResNet roots from BC-4!)"
echo "   Paired baselines:"
echo "     - Run #97 (propose=0): 101..=105=183.60 | 30001..=30005=185.80 | 10-seed=184.70"
echo "     - Champion (propose=0): 101..=105=180.80 | 30001..=30005=184.60 | 10-seed=182.70"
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

echo "--- [1/2] 8-ply beam.rs paired A/B: 101..=105 (RESNET_ROOT_PROPOSE=6, H=8) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 RESNET_ROOT_PROPOSE=6 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [2/2] Fast GPU detected: completing full 10-seed A/B on 30001..=30005 ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 RESNET_ROOT_PROPOSE=6 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30001
else
  echo "--- [2/2] T4 GPU detected: stopping cleanly after 101..=105 ---"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #98-GPU COMPLETE ==="
