#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #67-GPU (ZERO-SLOWDOWN PRE-FILTER A/B ~10 min!)"
echo "   Run #65+66 showed k=160 beat k=56 by -2.00 pcs across 7 paired seeds"
echo "   (30013..=30017: 186.80 vs 189.80, -3.00 pcs), at 1.9x wall-time cost."
echo "   Single variable changed: PREFILTER_MODEL=models/spatial_polaris195_bc.txt"
echo "     (Polaris-aligned linear pre-filter at FAST k=56; Stage-2B stays 20% BC-4 + 80% ResNet!)"
echo "   Paired baselines on 30013..=30017:"
echo "     BC-4 prefilter k=56  : 189.80 [190, 195, 185, 193, 186] (592s)"
echo "     BC-4 prefilter k=160 : 186.80 [187, 192, 176, 195, 184] (1140s)"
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

if [ "$NCORES" -ge 5 ]; then
  N_SEEDS=5
elif [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

echo "--- [1/1] Single-variable A/B: PREFILTER_MODEL=spatial_polaris195_bc.txt at k=56 on 30013.. (n=${N_SEEDS}) ---"
PREFILTER_MODEL=models/spatial_polaris195_bc.txt \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 30013

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #67-GPU COMPLETE ==="
