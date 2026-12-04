#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
echo "================================================================"
echo " Colab Run #92-GPU (VALUE-CALIBRATED SAFE-HTO DAGGER-1: vw=0.25, temp=0.50!)"
echo "   Directly addressing the Run #91 Diagnostic finding:"
echo "     - Run #81/#87/#90 all had +15% steeper within_std(V) (1.48-1.51 vs Champion 1.307)"
echo "       because val_weight=0.02 (only ~7% of loss) + temp=0.35 let 1-ply CE dominate V(s')."
echo "     - Hypothesis: boosting --val-weight 0.25 (~45% cross-state Value loss) + --temp 0.50"
echo "       calibrates V(s') for 8-ply beam.rs cross-branch pruning instead of 1-ply CE!"
echo "   Dataset: IDENTICAL Safe-HTO DAgger-1 (train=219,604, isolated val=2,142)"
echo "   Arch: C=48 B=4 unified, warm-start Champion, --max-neg 0 --seed 42 --git-push-best"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

BFDS=/tmp/polaris771_hto_dagger1.bfds
echo "--- [1/3] Exporting Safe-HTO DAgger-1 BFDS -> $BFDS ---"
./target/release/examples/export_polaris_bfds bfds_hto_dagger \
  scripts/polaris195_compact.json \
  "$BFDS" \
  scripts/polaris771_safe_hto_compact.json:1 \
  scripts/m5005_233_safe_hto_compact.json:2 \
  scripts/champ22_safe_hto_compact.json:4

OUT_CKPT=models/polaris771_hto_dagger1_vw25_t50_c48b4_u.pt
echo "--- [2/3] Training $OUT_CKPT (vw=0.25, temp=0.50, ep=4, bs=128, max-neg=0, auto-push) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS" \
  --channels 48 --blocks 4 \
  --epochs 4 --batch-size 128 --lr 1.2e-3 --wd 1e-4 \
  --val-weight 0.25 --max-neg 0 \
  --unified --temp 0.50 --seed 42 \
  --init-ckpt models/polaris195_m5005_resnet_c48b4_u.pt \
  --out "$OUT_CKPT" \
  --git-push-best --push-status

ls -lh "$OUT_CKPT"

echo "--- [3/3] Value Scale & Calibration Diagnostic vs Champion & Run #90 ---"
VAL_BFDS=/tmp/polaris_val13.bfds
./target/release/examples/export_polaris_bfds bfds_hto_dagger \
  scripts/polaris195_compact.json "$VAL_BFDS"
python3 scripts/diag_value_scale.py --data "$VAL_BFDS" \
  models/polaris195_m5005_resnet_c48b4_u.pt \
  models/polaris771_hto_dagger1_c48b4_u.pt \
  "$OUT_CKPT"

echo "=== Colab Run #92-GPU COMPLETE ==="
