#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #79-GPU (TRAIN-ONLY: POLARIS-784 4.0x DATA SCALING ~9 min!)"
echo "   Dataset: bfds_mix4 = 784 Flawless Polaris (124+71+589, 0 overlap) + 233 m5005"
echo "            = 1,017 unique elite games, 166,794 unique train decs, exact 2,142 val decs!"
echo "   1. polaris784_m5005_c48b4_u.pt (C=48 B=4, exact Champion architecture control)"
echo "   2. polaris784_m5005_c64b5_u.pt (C=64 B=5, capacity-matched to 4.0x Polaris data)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/4] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

echo "--- [1/4] Exporting bfds_mix4 (784 Polaris x1 + 233 m5005) ---"
BFDS_784=/tmp/polaris784_m5005_bfds.bin
./target/release/examples/export_polaris_bfds bfds_mix4 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/polaris_201_800_compact.json \
  scripts/m5005_elite_compact.json \
  "$BFDS_784" 1
ls -lh "$BFDS_784"

OUT_48=models/polaris784_m5005_c48b4_u.pt
OUT_64=models/polaris784_m5005_c64b5_u.pt

echo "--- [2/4] Training Polaris784 C=48 B=4 (exact Champion arch control) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_784" \
  --channels 48 --blocks 4 --epochs 10 --batch-size 64 \
  --lr 2e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --out "$OUT_48"
ls -lh "$OUT_48"

echo "--- [3/4] Training Polaris784 C=64 B=5 (capacity-matched scaling) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_784" \
  --channels 64 --blocks 5 --epochs 10 --batch-size 64 \
  --lr 2e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --out "$OUT_64"
ls -lh "$OUT_64"

echo "--- [4/4] Persisting Polaris784 checkpoints to git ---"
git add -f "$OUT_48" "$OUT_64"
if ! git diff --cached --quiet; then
  git commit -m "model(scale): persist polaris784_m5005 C=48 B=4 and C=64 B=5 from Colab Run #79 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_48 $OUT_64" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

echo "=== Colab Run #79-GPU COMPLETE ==="
