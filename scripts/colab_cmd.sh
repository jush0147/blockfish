#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #59-GPU (STRATEGY FUSION PROBE, ~12 min on 8-core!)"
echo "   Run #55 proved H=8 -> H=10 regressed by +6.00 pcs (180.80 -> 186.80)."
echo "   Hypothesis: With strong 2D Ordered Next-5 ResNet, shorter horizon"
echo "   (H=6 or H=5, within real Next-5!) reduces Strategy Fusion & speeds up 1.6x."
echo "   Champion: models/polaris195_m5005_resnet_c48b4_u.pt (a=80%, W=16, B=28, CVAR=25)"
echo "   Baseline (H=8) on 101..=105: 180.80 [175, 182, 182, 183, 182]"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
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

if [ "$NCORES" -ge 5 ]; then
  N_SEEDS=5
elif [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

echo "--- [1/2] Single-variable A/B: PIMC_H=6 (n=${N_SEEDS}, 101..) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=6 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 101

if [ "$NCORES" -ge 5 ]; then
  echo "--- [2/2] Single-variable A/B: PIMC_H=5 (exact Next-5 horizon, n=${N_SEEDS}, 101..) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=5 ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 101
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #59-GPU COMPLETE ==="
