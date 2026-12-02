#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #47-GPU (TRAIN-ONLY ~12 min, ZERO timeout risk!)"
echo "   2x FREE DATA via Exact Tetris Horizontal Mirror (--hflip)!"
echo "     c -> 9-c, S<->Z, J<->L (856 effective Legal p=5 games!)"
echo "   Model: BlockfishResNet C=64 B=4 (~370k params, --unified --hflip)"
echo "   Baseline to beat on exact same 2,142 Polaris-only val:"
echo "     Run #43 (C=48 B=4, no hflip): val_ce=0.8103, top1=74.09%, top3=93.98%"
echo "     (which JUST beat BC-4 by -3.77 pcs/game across 13 paired seeds!)"
echo "   Persistently saved -> models/polaris195_m5005_hflip_c64b4_u.pt"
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

echo "--- [1/2] Training BlockfishResNet C=64 B=4 (--unified --hflip, 9 ep, bs=128) ---"
CKPT=models/polaris195_m5005_hflip_c64b4_u.pt
python3 scripts/train_resnet.py \
  --data /tmp/mix3_bfds.bin \
  --channels 64 --blocks 4 --epochs 9 --batch-size 128 --max-neg 15 \
  --unified --hflip --temp 0.35 --lr 0.002 --wd 0.001 --val-weight 0.05 \
  --out "$CKPT"

echo "--- [2/2] Verifying & staging persistent checkpoint ($CKPT) ---"
ls -lh "$CKPT"
git add -f "$CKPT" || true
echo "=== Colab Run #47-GPU COMPLETE (checkpoint staged at $CKPT) ==="
