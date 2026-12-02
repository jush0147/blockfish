#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #44-GPU (EVAL-ONLY ~12 min, ZERO timeout risk!)"
echo "   Model: models/polaris195_m5005_resnet_c48b4_u.pt (val_ce=0.8103!)"
echo "   Engine: Lockstep beam.rs fullmlp_2stage_w16 (w=16 h=8 b=28 r=12 k=56)"
echo "   Blend: alpha=80% (20% BC-4 + 80% 2D ResNet, exact convex blend)"
echo "   Seeds: 101..=105 (vs BC-4 184.20) + 102015 (vs BC-4 168)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
ls -lh "$CKPT"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/2] Lockstep beam.rs fullmlp_2stage_w16 (a=80%) on 101..=105 ---"
echo "  (Baseline BC-4: 184.20 [184,184,176,184,193]; Run #42 0.8322 a=65%: 183.60 [176,185,184,185,188])"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

echo "--- [2/2] Lockstep beam.rs fullmlp_2stage_w16 (a=80%) on 102015 ---"
echo "  (Baseline BC-4: 168)"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 1 102015

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #44-GPU COMPLETE ==="
