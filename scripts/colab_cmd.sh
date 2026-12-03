#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #80-GPU (POLARIS-784 C=48 B=4 ONLY — FAST & SAFE!)"
echo "   Run #79 ALREADY hit val_ce=0.7417, top1=75.54%, top3=94.82% by Ep 3!!"
echo "   (vs Champion 0.8103 / 73.81% / 93.70% — massive -0.0686 drop with ZERO overfit!)"
echo "   Fix: 1 model per run + --batch-size 128 + --epochs 6 (~12-15m on T4, ~4m on L4)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

echo "--- [1/3] Exporting bfds_mix4 (784 Polaris x1 + 233 m5005) ---"
BFDS_784=/tmp/polaris784_m5005_bfds.bin
./target/release/examples/export_polaris_bfds bfds_mix4 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/polaris_201_800_compact.json \
  scripts/m5005_elite_compact.json \
  "$BFDS_784" 1
ls -lh "$BFDS_784"

OUT_48=models/polaris784_m5005_c48b4_u.pt

echo "--- [2/3] Training Polaris784 C=48 B=4 (batch=128, lr=2.5e-3, epochs=6) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_784" \
  --channels 48 --blocks 4 --epochs 6 --batch-size 128 \
  --lr 2.5e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --out "$OUT_48"
ls -lh "$OUT_48"

echo "--- [3/3] Persisting $OUT_48 to git ---"
git add -f "$OUT_48"
if ! git diff --cached --quiet; then
  git commit -m "model(scale): persist polaris784_m5005_c48b4_u.pt from Colab Run #80 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_48" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

echo "=== Colab Run #80-GPU COMPLETE ==="
