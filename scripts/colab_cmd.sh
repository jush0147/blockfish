#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #38-L4: Sweet-Spot 2D FiLM+SE Polaris ResNet (C=48 B=4)"
echo "                   (C=96 B=6 overfit at 1.23M params: val_ce 0.8685"
echo "                    vs C=32 B=3 78k params: val_ce 0.8596!)"
echo "                   + FAST LIVE GPU Legal p=5 Eval (greedy + PIMC)"
echo "                   (101..=105 & 102015; test20 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds & eval_resnet (release) ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example eval_resnet
./target/release/examples/export_polaris_bfds bfds scripts/polaris195_compact.json /tmp/polaris_bfds.bin

echo "--- [1/3] Training Sweet-Spot Unified 2D Polaris ResNet (C=48 B=4, 12 ep) ---"
python3 scripts/train_resnet.py \
  --data /tmp/polaris_bfds.bin \
  --channels 48 --blocks 4 --epochs 12 --batch-size 64 --max-neg 15 \
  --lr 0.002 --wd 0.001 --val-weight 0.20 --unified --temp 0.35 \
  --out /tmp/polaris_resnet_c48b4_u.pt

echo "--- [2/3] Live GPU Legal p=5 Eval: Pure 2D Polaris ResNet (greedy + 8-ply PIMC) ---"
SOCK=/tmp/polaris_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt /tmp/polaris_resnet_c48b4_u.pt --sock "$SOCK" &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK" /tmp/polaris_bfds.bin /tmp/polaris_resnet_c48b4_u.pt' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/eval_resnet --mode greedy --sock "$SOCK" --seed-start 101 --n-seeds 10
./target/release/examples/eval_resnet --mode pimc --sock "$SOCK" --seed-start 101 --n-seeds 5 \
  --worlds 16 --horizon 8 --beam 24 --max-per-root 6 --cvar 25 --val-w 1.0 --logit-w 0.0
./target/release/examples/eval_resnet --mode pimc --sock "$SOCK" --seed-start 102015 --n-seeds 1 \
  --worlds 16 --horizon 8 --beam 24 --max-per-root 6 --cvar 25 --val-w 1.0 --logit-w 0.0

echo "--- [3/3] Live GPU Legal p=5 Eval: Hybrid (BC-4 + 2D Polaris ResNet) ---"
./target/release/examples/eval_resnet --mode pimc --sock "$SOCK" --seed-start 101 --n-seeds 5 \
  --worlds 16 --horizon 8 --beam 24 --max-per-root 6 --cvar 25 --val-w 1.0 --logit-w 0.0 \
  --hybrid-model models/spatial_bc4.txt --delta-w 0.50

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #38-L4 COMPLETE ==="
