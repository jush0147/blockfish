#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #78-GPU (SINGLE-MODEL s202 PAIRED A/B ON 101..=105)"
echo "   Model: models/polaris195_m5005_s202_c48b4_u.pt (val_ce=0.7875, top1=74.88%, vmae=2.35)"
echo "   Locked search: fullmlp_2stage_w16_resnet (H=8, W=16, B=28, k=56, BC-4 pre, a=80%, cvar=+25)"
echo "   Paired Champion baseline (101..=105, n=5): 180.80 [175, 182, 182, 183, 182]"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_s202_c48b4_u.pt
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

echo "--- [1/1] Single-Model s202 in 8-ply beam.rs on 101..=105 (n=5) vs Champion 180.80 ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #78-GPU COMPLETE ==="
