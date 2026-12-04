#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
echo "================================================================"
echo " Colab Run #86-GPU (8-PLY BEAM.RS PAIRED A/B: POLARIS-784-PURE C=64 B=5!)"
echo "   Model: models/polaris784_pure_c64b5_u.pt (Ep 6: val_ce=0.7255, top1=76.24%, top3=95.00%)"
echo "          100% PURE 784 Polaris (zero BC-4 m5005 dilution), C=64 B=5, vw=0.05"
echo "   Locked search: fullmlp_2stage_w16_resnet (H=8, W=16, B=28, k=56, BC-4 pre, a=80%, cvar=+25)"
echo "   Paired baselines:"
echo "     101..=105    (n=5): Champion 180.80 [175, 182, 182, 183, 182] | Polaris784-C48 183.00"
echo "     30001..=30005(n=5): Champion 184.60 [183, 184, 180, 188, 188] | Polaris784-C48 184.40"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris784_pure_c64b5_u.pt
ls -lh "$CKPT"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/2] Polaris784-PURE C=64 B=5 in 8-ply beam.rs on 101..=105 (n=5) vs Champion 180.80 ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  echo "--- [2/2] Fast GPU (${GPU_NAME}) detected -> also running 30001..=30005 (n=5) vs Champion 184.60 ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30001
else
  echo "--- [2/2] Skipping 30001..=30005 on ${GPU_NAME} to stay safely under Colab timeout ---"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #86-GPU COMPLETE ==="
