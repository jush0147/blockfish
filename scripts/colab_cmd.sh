#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #72-GPU (MULTI-PLY VISIBLE-QUEUE BEAM D=2 & D=3 ~2-3 min!)"
echo "   Run #71 proved 1-ply Champion suffers severe OOD covariate shift (100% topout)."
echo "   Testing fast 100% legal p=5 visible-queue beam (D=2, D=3, W=4, kr=8):"
echo "   1. D=2 & D=3 greedy (alpha=100% & alpha=80% BC-4) on 101..=105 & dev20"
echo "   2. D=3 stochastic paired-seed (500001..=500008 x G=8 = 64 games, T=0.35, alpha=80%)"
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

echo "--- [1/4] D=2 W=4 kr=8 Greedy (alpha=100% & alpha=80%) on 101..=105 ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 101 --n-seeds 5 --group-size 1 --depth 2 --beam 4 --top-roots 8 \
  --temp 0.0 --alpha 100 --threads 5
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 101 --n-seeds 5 --group-size 1 --depth 2 --beam 4 --top-roots 8 \
  --temp 0.0 --alpha 80 --bc4-model models/spatial_bc4.txt --threads 5

echo "--- [2/4] D=3 W=4 kr=8 Greedy (alpha=100% & alpha=80%) on 101..=105 ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 101 --n-seeds 5 --group-size 1 --depth 3 --beam 4 --top-roots 8 \
  --temp 0.0 --alpha 100 --threads 5
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 101 --n-seeds 5 --group-size 1 --depth 3 --beam 4 --top-roots 8 \
  --temp 0.0 --alpha 80 --bc4-model models/spatial_bc4.txt --threads 5

echo "--- [3/4] D=3 W=4 kr=8 Greedy (alpha=80%) on FULL dev20 (30001..=30020) ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 30001 --n-seeds 20 --group-size 1 --depth 3 --beam 4 --top-roots 8 \
  --temp 0.0 --alpha 80 --bc4-model models/spatial_bc4.txt --threads 8

echo "--- [4/4] D=3 W=4 kr=8 Paired-Seed Stochastic (500001..=500008 x G=8 = 64 games, T=0.35, alpha=80%) ---"
./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 500001 --n-seeds 8 --group-size 8 --depth 3 --beam 4 --top-roots 8 \
  --temp 0.35 --alpha 80 --bc4-model models/spatial_bc4.txt --threads 8

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #72-GPU COMPLETE ==="
