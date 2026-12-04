#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #90-GPU (ON-POLICY SAFE-HTO DAGGER-1 TRAINING!)"
echo "   Dataset (train=219,604 decs, isolated val=2,142 decs / 13 untouched Polaris games):"
echo "     - Polaris-771 Safe-HTO (1x): 127,196 decs (57.9%) [177.26 -> 176.13]"
echo "     - m5005-233   Safe-HTO (2x):  77,136 decs (35.1%) [177.20 -> 175.25]"
echo "     - Champ-22    Safe-HTO (4x):  15,272 decs ( 7.0%) [186.86 -> 183.77]"
echo "     => Total on-policy beam.rs Safe-HTO share = 42.1% (restoring Champion's ~40% recovery share!)"
echo "   Model: C=48 B=4 unified temp=0.35, warm-start from Champion -> models/polaris771_hto_dagger1_c48b4_u.pt"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

BFDS=/tmp/polaris771_hto_dagger1.bfds
echo "--- [1/3] Exporting On-Policy Safe-HTO DAgger-1 BFDS -> $BFDS ---"
./target/release/examples/export_polaris_bfds bfds_hto_dagger \
  scripts/polaris195_compact.json \
  "$BFDS" \
  scripts/polaris771_safe_hto_compact.json:1 \
  scripts/m5005_233_safe_hto_compact.json:2 \
  scripts/champ22_safe_hto_compact.json:4

OUT_CKPT=models/polaris771_hto_dagger1_c48b4_u.pt
echo "--- [2/3] Training $OUT_CKPT (4 epochs, warm-start from Champion, auto-push best) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS" \
  --channels 48 --blocks 4 \
  --epochs 4 --batch-size 128 --lr 1.2e-3 --wd 1e-4 \
  --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 42 \
  --init-ckpt models/polaris195_m5005_resnet_c48b4_u.pt \
  --out "$OUT_CKPT" \
  --git-push-best --push-status

ls -lh "$OUT_CKPT"

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [3/3] Fast GPU detected: running bonus 5-seed paired 8-ply A/B (101..=105) ---"
  cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
    --example bench_legal
  SOCK=/tmp/beam_resnet.sock
  rm -f "$SOCK"
  python3 scripts/resnet_eval_server.py --ckpt "$OUT_CKPT" --sock "$SOCK" --max-chunk 16384 &
  SRV_PID=$!
  trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
  for _ in $(seq 1 40); do
    [ -S "$SOCK" ] && break
    sleep 0.5
  done
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101
  kill $SRV_PID 2>/dev/null || true
  wait $SRV_PID 2>/dev/null || true
else
  echo "--- [3/3] T4 GPU detected: skipping inline 8-ply eval to stay well within timeout (will run in Run #91) ---"
fi

echo "=== Colab Run #90-GPU COMPLETE ==="
