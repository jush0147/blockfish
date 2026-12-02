#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #56-GPU (TRAIN-ONLY ~11 min, IMMEDIATE CKPT PUSH!)"
echo "   Hypothesis: --unified with temp=0.35 + vw=0.05 stretches V(s')"
echo "   delta to satisfy 1-ply CE, distorting multi-ply rem_g tradeoffs."
echo "   Controlled test on EXACT Champion setup (C=48 B=4, 195 Polaris x2 + 233 m5005):"
echo "     temp=0.35, vw=0.05 (Champion) -> temp=0.20, vw=0.25"
echo "   Immediately committed & pushed -> models/polaris195_m5005_t020_c48b4_u.pt"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building export_polaris_bfds & exporting 101k BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  /tmp/mix3_bfds.bin 2
trap 'rm -f /tmp/mix3_bfds.bin' EXIT

echo "--- [1/2] Training Value-Calibrated BlockfishResNet C=48 B=4 (temp=0.20, vw=0.25, 9 ep) ---"
CKPT=models/polaris195_m5005_t020_c48b4_u.pt
python3 scripts/train_resnet.py \
  --data /tmp/mix3_bfds.bin \
  --channels 48 --blocks 4 --epochs 9 --batch-size 128 --max-neg 15 \
  --unified --temp 0.20 --lr 0.002 --wd 0.001 --val-weight 0.25 \
  --out "$CKPT"

echo "--- [2/2] Immediately committing & pushing checkpoint ($CKPT) ---"
ls -lh "$CKPT"
git add -f "$CKPT"
git commit -m "ckpt(resnet): save value-calibrated C=48 B=4 (temp=0.20, vw=0.25) from Run #56 [skip ci]" || true
git push origin HEAD || true
echo "=== Colab Run #56-GPU COMPLETE (checkpoint pushed: $CKPT) ==="
