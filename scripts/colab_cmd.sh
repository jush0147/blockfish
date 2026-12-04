#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
echo "================================================================"
echo " Colab Run #85-GPU (RESUME POLARIS-784 PURE C=64 B=5 Ep 4..6!)"
echo "   Resuming from auto-saved models/polaris784_pure_c64b5_u.pt (Ep 3 val_ce=0.7826)"
echo "   3 more epochs (lr=6e-4 -> 1e-5, bs=128, vw=0.05) + --git-push-best every epoch!"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

echo "--- [1/3] Exporting bfds_mix4 PURE Polaris784 (m5005=none) ---"
BFDS_PURE=/tmp/polaris784_pure_bfds.bin
./target/release/examples/export_polaris_bfds bfds_mix4 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/polaris_201_800_compact.json \
  none \
  "$BFDS_PURE" 1
ls -lh "$BFDS_PURE"

OUT_PT=models/polaris784_pure_c64b5_u.pt
ls -lh "$OUT_PT"

echo "--- [2/3] Resuming Polaris784-PURE C=64 B=5 (ep=3, lr=6e-4, bs=128, auto-push) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_PURE" \
  --init-ckpt "$OUT_PT" \
  --channels 64 --blocks 5 --epochs 3 --batch-size 128 \
  --lr 6.0e-4 --wd 1e-4 --val-weight 0.05 --max-neg 0 \
  --unified --temp 0.35 --seed 1042 \
  --git-push-best \
  --out "$OUT_PT"
ls -lh "$OUT_PT"

echo "--- [3/3] Final git sync check for $OUT_PT ---"
git add -f "$OUT_PT"
if ! git diff --cached --quiet; then
  git commit -m "model(scale): persist resumed polaris784_pure_c64b5_u.pt from Colab Run #85 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_PT" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
else
  echo "GIT_ALREADY_PUSHED: $OUT_PT"
fi

echo "=== Colab Run #85-GPU COMPLETE ==="
