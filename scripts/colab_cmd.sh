#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #52-GPU (SINGLE-VARIABLE SEARCH A/B, ~9 min on L4!)"
echo "   Champion: models/polaris195_m5005_resnet_c48b4_u.pt (C=48 B=4, a=80%)"
echo "   Single variable changed: RESNET_ROOT_PROPOSE=6 (vs 0)"
echo "     (1-ply pre-spawn ResNet rescues top-6 moves if Stage-1 BC-4 pruned them)"
echo "   Baseline (RESNET_ROOT_PROPOSE=0) on 101..=105:"
echo "     Champion: 180.80 [175, 182, 182, 183, 182] (max=183)"
echo "     BC-4    : 184.20 [184, 184, 176, 184, 193] (max=193)"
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

if [ "$NCORES" -ge 5 ]; then
  N_SEEDS=5
elif [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

echo "--- [1/1] Single-variable A/B: 101.. (n=${N_SEEDS}, a=80%, RESNET_ROOT_PROPOSE=6) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 RESNET_ROOT_PROPOSE=6 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 101

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #52-GPU COMPLETE ==="
