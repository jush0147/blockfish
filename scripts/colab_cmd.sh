#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #41-GPU: Lockstep R×W GPU Batching in beam.rs"
echo "                    (128x fewer GPU calls/move, bit-identical!)"
echo "                    Using persisted models/polaris_resnet_c32b3_u.pt"
echo "                    1) Equivalence + speedup check on 101..=105 (a=65%)"
echo "                    2) Strict Paired dev20 (30001..=30020): a=0% vs 50% vs 65% vs 80%"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/5] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris_resnet_c32b3_u.pt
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

echo "--- [1/5] Lockstep Equivalence + Speedup Check: 101..=105 (a=65%, Run #40 was 182.80 in 1635.9s) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=65 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

echo "--- [2/5] Strict Paired dev20 (30001..=30020): BC-4 Baseline (a=0%) ---"
./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16 20 30001

echo "--- [3/5] Strict Paired dev20 (30001..=30020): a=65% (35% BC-4 + 65% 2D Polaris ResNet) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=65 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 20 30001

echo "--- [4/5] Strict Paired dev20 (30001..=30020): a=50% (50% BC-4 + 50% 2D Polaris ResNet) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=50 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 20 30001

echo "--- [5/5] Strict Paired dev20 (30001..=30020): a=80% (20% BC-4 + 80% 2D Polaris ResNet) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 20 30001

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #41-GPU COMPLETE ==="
