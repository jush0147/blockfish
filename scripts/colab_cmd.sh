#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #91-GPU (VALUE-SCALE DIAGNOSTIC + 8-PLY PAIRED A/B FOR DAGGER-1!)"
echo "   1) 15s Value Scale & Cross-State Calibration Diagnostic on 13 untouched Polaris val games:"
echo "      Champion vs Run #81 (Polaris784) vs Run #87 (Safe-HTO) vs Run #90 (Safe-HTO DAgger-1)"
echo "   2) 8-ply beam.rs paired A/B for models/polaris771_hto_dagger1_c48b4_u.pt on 30001..=30005"
echo "      (+ 30006..=30010 on L4/A100/H100; completes 10-seed / 15-seed paired dev comparison)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds & bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal

echo "--- [1/3] Running Value Scale & Calibration Diagnostic (13 untouched Polaris val games) ---"
VAL_BFDS=/tmp/polaris_val13.bfds
./target/release/examples/export_polaris_bfds bfds_hto_dagger \
  scripts/polaris195_compact.json "$VAL_BFDS"
python3 scripts/diag_value_scale.py --data "$VAL_BFDS" \
  models/polaris195_m5005_resnet_c48b4_u.pt \
  models/polaris784_m5005_c48b4_u.pt \
  models/polaris771_hto_m5005_c48b4_u.pt \
  models/polaris771_hto_dagger1_c48b4_u.pt

CKPT=models/polaris771_hto_dagger1_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [2/3] 8-ply beam.rs paired A/B: 30001..=30005 (completes 10-seed dev comparison) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30001

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [3/3] Fast GPU detected: extending 8-ply paired A/B to 30006..=30010 ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30006
else
  echo "--- [3/3] T4 GPU detected: stopping cleanly after 30001..=30005 ---"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #91-GPU COMPLETE ==="
