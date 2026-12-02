#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #45-GPU (AUTO-ADAPTIVE 1-WAVE <= 12 min!)"
echo "   Model: models/polaris195_m5005_resnet_c48b4_u.pt (val_ce=0.8103)"
echo "   Already completed in Run #44: 101=175 (-9 vs BC-4!), 102=182 (-2!)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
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

if [ "$NCORES" -ge 4 ]; then
  echo "--- [1/2] >=4 cores: running 103..=105 (3 seeds, 1 wave ~11 min) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 3 103
  echo "--- [2/2] Running 102015 (1 seed) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 1 102015
else
  echo "--- [1/1] 2 cores detected: running 103..=104 (2 seeds, strictly 1 wave ~11 min!) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 2 103
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #45-GPU COMPLETE ==="
