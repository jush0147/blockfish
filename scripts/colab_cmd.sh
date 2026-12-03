#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #70-GPU (GRPO ROLLOUT ENGINE & 1-PLY BASELINE ~2 min!)"
echo "   Pivot to Direct On-Policy RL (GRPO / Paired-Seed Self-Play)"
echo "   1. 1-ply Greedy Champion (alpha=100% and alpha=80% BC-4) on 101..=105 & dev20"
echo "   2. Stochastic Paired-Seed Rollouts (16 fresh seeds x G=8 = 128 games)"
echo "      at T=0.20 and T=0.35 to measure throughput, topout%, and best_of_8 spread"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/4] Building grpo_rollout ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example grpo_rollout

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

echo "--- [1/4] 1-ply Greedy Pure Champion (alpha=100%) on 101..=105 & dev20 ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 101 --n-seeds 5 --group-size 1 --temp 0.0 --alpha 100 --threads 8
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 30001 --n-seeds 20 --group-size 1 --temp 0.0 --alpha 100 --threads 8

echo "--- [2/4] 1-ply Greedy Blended Champion (alpha=80% + 20% BC-4) on 101..=105 & dev20 ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 101 --n-seeds 5 --group-size 1 --temp 0.0 \
  --alpha 80 --bc4-model models/spatial_bc4.txt --threads 8
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 30001 --n-seeds 20 --group-size 1 --temp 0.0 \
  --alpha 80 --bc4-model models/spatial_bc4.txt --threads 8

echo "--- [3/4] Paired-Seed Stochastic Rollouts (500001..=500016 x G=8 = 128 games, T=0.20, alpha=100%) ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 500001 --n-seeds 16 --group-size 8 --temp 0.20 --alpha 100 --threads 8

echo "--- [4/4] Paired-Seed Stochastic Rollouts (500001..=500016 x G=8 = 128 games, T=0.35, alpha=100%) ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 500001 --n-seeds 16 --group-size 8 --temp 0.35 --alpha 100 --threads 8

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #70-GPU COMPLETE ==="
