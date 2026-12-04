#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #94-GPU (FULL dev20 CHALLENGE: Polaris771-SafeHTO @ resid_scale=0.85!)"
echo "   U-curve confirmed on 10-seed paired dev (Polaris771-SafeHTO, val_ce=0.7156):"
echo "     - s=1.00: 183.80 | s=0.85: 182.80 (SHARP OPTIMUM!) | s=0.75: 185.20"
echo "   Already leads Champion on 30001..=30005: 182.60 vs 184.60 (-2.00 pcs/game)!"
echo "   Now extending to 30006..=30010 (+ 30011..=30015 on L4) toward full dev20 vs Champion (184.35)!"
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

echo "--- [1/2] 8-ply beam.rs dev20 part 2: 30006..=30010 (resid_scale=0.85) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30006

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [2/2] Fast GPU detected: running dev20 part 3 (30011..=30015) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30011
else
  echo "--- [2/2] T4 GPU detected: stopping cleanly after 30006..=30010 ---"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #94-GPU COMPLETE ==="
