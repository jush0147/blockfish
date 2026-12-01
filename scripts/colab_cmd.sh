#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #37-L4: Scaling 2D FiLM+SE ResNet on Polaris (C=96, B=6)"
echo "                   + FIRST LIVE GPU Legal p=5 Evaluation!"
echo "                   (101..=105 & 102015; test20 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/4] Building export_polaris_bfds & eval_resnet (release) ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example eval_resnet
./target/release/examples/export_polaris_bfds bfds scripts/polaris195_compact.json /tmp/polaris_bfds.bin

echo "--- [1/4] Training Unified 2D FiLM+SE ResNet (C=96 B=6, unified, 20 ep) ---"
python3 scripts/train_resnet.py \
  --data /tmp/polaris_bfds.bin \
  --channels 96 --blocks 6 --epochs 20 --batch-size 64 --max-neg 23 \
  --lr 0.0015 --val-weight 0.20 --unified --temp 0.35 \
  --out /tmp/polaris_resnet_c96b6_u.pt

echo "--- [2/4] Training Dual-Head 2D FiLM+SE ResNet (C=96 B=6, 20 ep) ---"
python3 scripts/train_resnet.py \
  --data /tmp/polaris_bfds.bin \
  --channels 96 --blocks 6 --epochs 20 --batch-size 64 --max-neg 23 \
  --lr 0.0015 --val-weight 0.05 \
  --out /tmp/polaris_resnet_c96b6_dual.pt

echo "--- [3/4] Live GPU Legal p=5 Eval: Unified 2D Polaris ResNet (C=96 B=6) ---"
SOCK=/tmp/polaris_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt /tmp/polaris_resnet_c96b6_u.pt --sock "$SOCK" &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK" /tmp/polaris_bfds.bin' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/eval_resnet --mode greedy --sock "$SOCK" --seed-start 101 --n-seeds 10
./target/release/examples/eval_resnet --mode pimc --sock "$SOCK" --seed-start 101 --n-seeds 5 \
  --worlds 16 --horizon 8 --beam 24 --max-per-root 6 --cvar 25 --val-w 1.0 --logit-w 0.0
./target/release/examples/eval_resnet --mode pimc --sock "$SOCK" --seed-start 102015 --n-seeds 1 \
  --worlds 16 --horizon 8 --beam 24 --max-per-root 6 --cvar 25 --val-w 1.0 --logit-w 0.0

echo "--- [4/4] Live GPU Legal p=5 Eval: Dual-Head 2D Polaris ResNet (greedy + pimc) ---"
kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt /tmp/polaris_resnet_c96b6_dual.pt --sock "$SOCK" &
SRV_PID=$!
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/eval_resnet --mode greedy --sock "$SOCK" --seed-start 101 --n-seeds 10
./target/release/examples/eval_resnet --mode pimc --sock "$SOCK" --seed-start 101 --n-seeds 5 \
  --worlds 16 --horizon 8 --beam 24 --max-per-root 6 --cvar 25 --val-w 1.0 --logit-w 0.25

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #37-L4 COMPLETE ==="
