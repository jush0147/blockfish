#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #43-GPU (TRAIN-ONLY ~10 min, ZERO timeout risk!)"
echo "   ALL 195 Polaris (124+71, 2x train) + 233 m5005 elite (1x)"
echo "   = 98,891 train decisions (5.4x vs Run #40!) / 2,142 Polaris val"
echo "   Model: BlockfishResNet C=48 B=4 (210k params, --unified, 9 ep)"
echo "   Persistently saved -> models/polaris195_m5005_resnet_c48b4_u.pt"
echo "   (Eval will run separately in Run #44 so each run stays <=11 min!)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building export_polaris_bfds & exporting 101k-decision BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  /tmp/mix3_bfds.bin 2
trap 'rm -f /tmp/mix3_bfds.bin' EXIT

echo "--- [1/2] Training BlockfishResNet C=48 B=4 (--unified, 9 ep, bs=128) ---"
CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
python3 scripts/train_resnet.py \
  --data /tmp/mix3_bfds.bin \
  --channels 48 --blocks 4 --epochs 9 --batch-size 128 --max-neg 15 \
  --unified --temp 0.35 --lr 0.002 --wd 0.001 --val-weight 0.05 \
  --out "$CKPT"

echo "--- [2/2] Verifying & staging persistent checkpoint ($CKPT) ---"
ls -lh "$CKPT"
git add -f "$CKPT" || true
echo "=== Colab Run #43-GPU COMPLETE (checkpoint staged at $CKPT) ==="
