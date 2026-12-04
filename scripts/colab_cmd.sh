#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
echo "================================================================"
echo " Colab Run #87-GPU (TRAIN: POLARIS-771 SAFE-HTO C=48 B=4 SINGLE-VAR A/B!)"
echo "   Exact single-variable A/B vs Run #81 Polaris784 C=48 B=4 (val_ce=0.7194, 10-seed=183.70):"
echo "     Dataset: bfds_hto = 771 Pure-CPU Safe-HTO Polaris (177.26 -> 176.13, min=160)"
echo "                       + 233 m5005 + EXACT untouched 2,142 Polaris-only val!"
echo "     Arch/Recipe: IDENTICAL to Run #81 (C=48 B=4, warm-start Champion, ep=4, bs=128, lr=1.2e-3)"
echo "     Crash-proof: --git-push-best pushes every *BEST* epoch immediately to GitHub!"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

echo "--- [1/3] Exporting bfds_hto (untouched 13 val + 771 Safe-HTO Polaris + 233 m5005) ---"
BFDS_HTO=/tmp/polaris771_hto_m5005_bfds.bin
./target/release/examples/export_polaris_bfds bfds_hto \
  scripts/polaris195_compact.json \
  scripts/polaris771_safe_hto_compact.json \
  scripts/m5005_elite_compact.json \
  "$BFDS_HTO" 1
ls -lh "$BFDS_HTO"

INIT_CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
OUT_PT=models/polaris771_hto_m5005_c48b4_u.pt

echo "--- [2/3] Training Polaris771-SafeHTO C=48 B=4 (exact Run #81 recipe, ep=4, bs=128, auto-push) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_HTO" \
  --init-ckpt "$INIT_CKPT" \
  --channels 48 --blocks 4 --epochs 4 --batch-size 128 \
  --lr 1.2e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --git-push-best \
  --out "$OUT_PT"
ls -lh "$OUT_PT"

echo "--- [3/3] Final git sync check for $OUT_PT ---"
git add -f "$OUT_PT"
if ! git diff --cached --quiet; then
  git commit -m "model(hto): persist polaris771_hto_m5005_c48b4_u.pt from Colab Run #87 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_PT" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
else
  echo "GIT_ALREADY_PUSHED: $OUT_PT"
fi

echo "=== Colab Run #87-GPU COMPLETE ==="
