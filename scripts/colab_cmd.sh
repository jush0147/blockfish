#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #81-GPU (POLARIS-784 C=48 B=4 — WARM-START + PER-EPOCH AUTO-PUSH!)"
echo "   Run #80 ALREADY hit val_ce=0.7301, top1=76.70%, top3=95.05% at Ep 4 before timeout!"
echo "   Fix: 1) Warm-start from Champion (val_ce=0.8103) -> converges in 3-4 epochs (~18m T4)"
echo "        2) --git-push-best pushes checkpoint to GitHub after EVERY *BEST* epoch!"
echo "           (ZERO lost work even if Colab ever disconnects mid-run!)"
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

INIT_CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
OUT_48=models/polaris784_m5005_c48b4_u.pt

echo "--- [2/3] Training Polaris784 C=48 B=4 (warm-start from Champion, ep=4, bs=128, auto-push) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_784" \
  --init-ckpt "$INIT_CKPT" \
  --channels 48 --blocks 4 --epochs 4 --batch-size 128 \
  --lr 1.2e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --git-push-best \
  --out "$OUT_48"
ls -lh "$OUT_48"

echo "--- [3/3] Final git sync check for $OUT_48 ---"
git add -f "$OUT_48"
if ! git diff --cached --quiet; then
  git commit -m "model(scale): persist polaris784_m5005_c48b4_u.pt from Colab Run #81 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_48" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
else
  echo "GIT_ALREADY_PUSHED: $OUT_48"
fi

echo "=== Colab Run #81-GPU COMPLETE ==="
