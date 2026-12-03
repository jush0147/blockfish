#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #69-GPU (PAIRED A/B ON 30018..=30020 ~9 min!)"
echo "   Testing combined Stage-2A upgrade: Polaris195 prefilter + PIMC_K=112"
echo "   Paired baseline (BC-4 pre k=56, Run #68) on 30018..=30020:"
echo "     179.33 [30018:182, 30019:183, 30020:173] (490.9s)"
echo "   Champion FULL 20/20 dev20 (30001..=30020): 184.35 [173..195], 0% topout"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
ls -lh "$CKPT" models/spatial_polaris195_bc.txt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/1] Champion (Polaris195 pre + k=112) on 30018..=30020 (n=3) ---"
PREFILTER_MODEL=models/spatial_polaris195_bc.txt \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_K=112 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 3 30018

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #69-GPU COMPLETE ==="
