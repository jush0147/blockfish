#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
echo "================================================================"
echo " Colab Run #96-GPU (LOCAL K=10 LOW-VARIANCE VALUE TRAINING: BFDS0002, vw=0.25, temp=0.35!)"
echo "   Run #95 proved H=10 search is +3.80 WORSE (188.40 vs 184.60) due to PIMC strategy fusion"
echo "   + 1-ply CE Value over-optimism -> isolating Value Learning as the #1 bottleneck!"
echo "   New Target (BFDS0002, 0.01-pc centipiece precision, exact afterstate index):"
echo "     y_10(s'_t) = (t_end - t) + 1.65 * rem_g_after[t_end]  (t_end = first step clearing >=10 more garbage lines)"
echo "   Hyperparams: C=48 B=4 unified, --val-weight 0.25 --temp 0.35 (T fixed!) --max-neg 0 --seed 42"
echo "   Dataset: 771 Safe-HTO Polaris (1x) + 233 Safe-HTO m5005 (2x) + 22 Safe-HTO Champ (4x)"
echo "            (train=219,604, isolated val=2,142; test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

BFDS=/tmp/polaris771_hto_dagger1_k10.bfds
echo "--- [1/3] Exporting BFDS0002 (K=10 local centipiece afterstate targets) -> $BFDS ---"
./target/release/examples/export_polaris_bfds bfds_hto_dagger_k 10 \
  scripts/polaris195_compact.json \
  "$BFDS" \
  scripts/polaris771_safe_hto_compact.json:1 \
  scripts/m5005_233_safe_hto_compact.json:2 \
  scripts/champ22_safe_hto_compact.json:4

OUT_CKPT=models/polaris771_hto_dagger1_k10_vw25_c48b4_u.pt
echo "--- [2/3] Training $OUT_CKPT (K=10, vw=0.25, temp=0.35, ep=4, bs=128, max-neg=0, auto-push) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS" \
  --channels 48 --blocks 4 \
  --epochs 4 --batch-size 128 --lr 1.2e-3 --wd 1e-4 \
  --val-weight 0.25 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --init-ckpt models/polaris195_m5005_resnet_c48b4_u.pt \
  --out "$OUT_CKPT" \
  --git-push-best --push-status

ls -lh "$OUT_CKPT"

echo "--- [3/3] Value Scale & Calibration Diagnostic (on untouched BFDS0001 & BFDS0002 val13) ---"
VAL_V1=/tmp/polaris_val13_v1.bfds
VAL_V2=/tmp/polaris_val13_k10.bfds
./target/release/examples/export_polaris_bfds bfds_hto_dagger scripts/polaris195_compact.json "$VAL_V1"
./target/release/examples/export_polaris_bfds bfds_hto_dagger_k 10 scripts/polaris195_compact.json "$VAL_V2"
echo "[Full-game rem_pcs val13]"
python3 scripts/diag_value_scale.py --data "$VAL_V1" \
  models/polaris195_m5005_resnet_c48b4_u.pt \
  models/polaris771_hto_m5005_c48b4_u.pt \
  models/polaris771_hto_dagger1_c48b4_u.pt \
  "$OUT_CKPT"
echo "[Local K=10 afterstate val13]"
python3 scripts/diag_value_scale.py --data "$VAL_V2" \
  models/polaris195_m5005_resnet_c48b4_u.pt \
  models/polaris771_hto_m5005_c48b4_u.pt \
  "$OUT_CKPT"

echo "=== Colab Run #96-GPU COMPLETE ==="
