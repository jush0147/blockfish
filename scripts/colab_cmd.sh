#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #68-GPU (UNTOUCHED dev20 30018..=30020 ~7 min!)"
echo "   Completes FULL 20/20 dev20 (30001..=30020) for Champion!"
echo "   AND establishes untouched baseline for Run #69 (Polaris195 pre k=112)"
echo "   Champion: models/polaris195_m5005_resnet_c48b4_u.pt (a=80%, H=8, k=56, CVAR=25)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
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

echo "--- [1/1] Champion (BC-4 pre k=56) on UNTOUCHED 30018..=30020 (n=3) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 3 30018

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #68-GPU COMPLETE ==="
