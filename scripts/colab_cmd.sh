#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #36: 2D Spatial FiLM+SE ResNet Watershed on Polaris"
echo "                [1] Order-Blind 2D ResNet (Placebo, C=32, B=3)"
echo "                [2] Ordered Next-5 2D ResNet (C=32, B=3)"
echo "                Strict game-level 90%/10% split (ZERO overlap)"
echo "                Direct test vs SpatialValueModel 71.94% ceiling!"
echo "                (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds & generating BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --example export_polaris_bfds
./target/release/examples/export_polaris_bfds bfds scripts/polaris195_compact.json /tmp/polaris_bfds.bin

echo "--- [1/3] 2D FiLM+SE ResNet (ORDER-BLIND Placebo, C=32 B=3, 8 ep) ---"
OMP_NUM_THREADS=$(nproc) MKL_NUM_THREADS=$(nproc) python3 scripts/train_resnet.py \
  --data /tmp/polaris_bfds.bin \
  --channels 32 --blocks 3 --epochs 8 --batch-size 64 --max-neg 15 \
  --lr 0.002 --val-weight 0.05 --order-blind \
  --out /tmp/polaris_resnet_ob.pt

echo "--- [2/3] 2D FiLM+SE ResNet (ORDERED NEXT-5, C=32 B=3, 8 ep) ---"
OMP_NUM_THREADS=$(nproc) MKL_NUM_THREADS=$(nproc) python3 scripts/train_resnet.py \
  --data /tmp/polaris_bfds.bin \
  --channels 32 --blocks 3 --epochs 8 --batch-size 64 --max-neg 15 \
  --lr 0.002 --val-weight 0.05 \
  --out /tmp/polaris_resnet_ord.pt

rm -f /tmp/polaris_bfds.bin /tmp/polaris_resnet_ob.pt /tmp/polaris_resnet_ord.pt
echo "=== Colab Run #36 COMPLETE ==="
