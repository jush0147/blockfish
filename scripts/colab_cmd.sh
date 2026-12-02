#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #61-GPU (TRAIN-ONLY ~7 min!): 8-PLY SEARCH-VALUE DISTILLATION!"
echo "   Init: Champion models/polaris195_m5005_resnet_c48b4_u.pt (C=48 B=4)"
echo "   Joint training:"
echo "     - 195 Polaris x2 + 233 m5005 (BFDS0001)"
echo "     - data/champ_sv_b01.bin (BFSV0001: 1,298 clean decs / 9,500 cands)"
echo "       Shift-invariant Soft-KL (tau_s=0.50) + Clipped Relative Margin (w=0.30)"
echo "   Out: models/polaris195_sv1_c48b4_u.pt (joint val_ce + vw*val_vmae selection)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building export_polaris_bfds & exporting BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  /tmp/mix3_bfds.bin 2
trap 'rm -f /tmp/mix3_bfds.bin' EXIT

echo "--- [1/2] Fine-tuning Champion with 8-ply Search-Value Distillation (5 ep) ---"
CKPT=models/polaris195_sv1_c48b4_u.pt
python3 scripts/train_distill_sv.py \
  --data /tmp/mix3_bfds.bin \
  --sv data/champ_sv_b01.bin \
  --init-ckpt models/polaris195_m5005_resnet_c48b4_u.pt \
  --out "$CKPT" \
  --epochs 5 --batch-size 128 --sv-batch-size 64 --max-neg 15 \
  --lr 0.0003 --wd 0.001 --val-weight 0.05 --sv-weight 0.50 --tau-s 0.50 --margin-w 0.30

echo "--- [2/2] Staging & persisting distilled checkpoint ($CKPT) ---"
ls -lh "$CKPT"
git add -f "$CKPT"
if git commit -m "ckpt(distill): save 8-ply search-value distilled C=48 B=4 from Run #61 [skip ci]"; then
  if git pull --rebase origin HEAD && git push origin HEAD; then
    echo "PUSH STATUS: SUCCESS ($CKPT persisted to GitHub)"
  else
    echo "PUSH STATUS: DIRECT PUSH FAILED (worker will retry on exit)"
  fi
fi
echo "=== Colab Run #61-GPU COMPLETE ==="
