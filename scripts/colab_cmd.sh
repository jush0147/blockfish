#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #40-GPU: 2D FiLM+SE Ordered Next-5 ResNet (C=32 B=3)"
echo "                    WIRED DIRECTLY INTO beam.rs (plies 1..8!)"
echo "                    Exact convex blend: (1-a)*BC4 + a*ResNet"
echo "                    Persistent ckpt -> models/polaris_resnet_c32b3_u.pt"
echo "                    Strict paired A/B vs beam.rs BC-4 (184.20 / 168)"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/5] Building export_polaris_bfds & bench_legal + exporting BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal
./target/release/examples/export_polaris_bfds bfds scripts/polaris195_compact.json /tmp/polaris_bfds.bin

echo "--- [1/5] Training Standalone Unified BlockfishResNet (C=32 B=3, 12 ep) ---"
CKPT=models/polaris_resnet_c32b3_u.pt
python3 scripts/train_resnet.py \
  --data /tmp/polaris_bfds.bin \
  --channels 32 --blocks 3 --epochs 12 --batch-size 64 --max-neg 15 \
  --unified --temp 0.35 --lr 0.002 --wd 0.001 --val-weight 0.05 \
  --out "$CKPT"
ls -lh "$CKPT"
# Ensure checkpoint is staged so Colab worker's git commit ALWAYS persists it!
git add -f "$CKPT" || true

echo "--- [2/5] Starting Multi-Client Micro-Batching GPU Eval Server ($CKPT) ---"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK" /tmp/polaris_bfds.bin' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [3/5] beam.rs fullmlp_2stage_w16 + 2D ResNet (alpha=35% convex blend) ---"
echo "  (Baseline alpha=0% BC-4 on 101..=105 = 184.20 [184,184,176,184,193], 102015 = 168)"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=35 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=35 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 1 102015

echo "--- [4/5] beam.rs fullmlp_2stage_w16 + 2D ResNet (alpha=65% convex blend) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=65 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=65 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 1 102015

echo "--- [5/5] beam.rs fullmlp_2stage_w16 + PURE 2D ResNet (alpha=100%, ZERO BC-4 MLP) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=100 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=100 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 1 102015

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #40-GPU COMPLETE (checkpoint persisted at $CKPT) ==="
