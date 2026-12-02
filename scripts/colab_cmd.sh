#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #46-GPU (AUTO-ADAPTIVE 1-WAVE <= 10 min!)"
echo "   Model: models/polaris195_m5005_resnet_c48b4_u.pt (val_ce=0.8103)"
echo "   101..=105 ALREADY PROVEN: 180.80 (-3.40 vs BC-4 184.20!, max 193->183)"
echo "   Now: Strict Paired dev20 A/B vs BC-4 (Run #41 recorded exact scores!)"
echo "     BC-4 30001..=30008 (n=8): mean=187.13 [183,191,196,190,193,185,189,180]"
echo "     BC-4 30001..=30004 (n=4): mean=190.00 [183,191,196,190]"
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

if [ "$NCORES" -ge 8 ]; then
  N_SEEDS=8
elif [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

echo "--- [1/1] Running strictly 1 wave: dev20 30001.. (n=${N_SEEDS}, a=80%, ~9 min) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 30001

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #46-GPU COMPLETE ==="
