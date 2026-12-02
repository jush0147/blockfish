#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #55-GPU (SINGLE-VARIABLE SEARCH A/B, ~12 min!)"
echo "   Champion: models/polaris195_m5005_resnet_c48b4_u.pt (C=48 B=4, a=80%, cvar=+25)"
echo "   Single variable changed: PIMC_H=10 (10-ply lookahead vs 8-ply)"
echo "   Baselines on 101..=105:"
echo "     BC-4 (a=0%, h=8)      : 184.20 [184, 184, 176, 184, 193]"
echo "     Champion (a=80%, h=8) : 180.80 [175, 182, 182, 183, 182]"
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

echo "--- [1/1] Single-variable A/B: 101.. (n=${N_SEEDS}, a=80%, cvar=+25, PIMC_H=10) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=10 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 101

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #55-GPU COMPLETE ==="
