#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #63-GPU (UNTOUCHED dev20 HOLDOUT ~9 min!): Champion Baseline"
echo "   Run #62 (SV-Distilled sv1 on 101..=105): 182.00 [180,183,175,187,185]"
echo "     with record-low cov=23.4, cov_nxt=14.2%, nds=61.80!"
echo "   Now: Clean paired head-to-head on UNTOUCHED dev20 seeds 30013..=30017!"
echo "     Run #63 = Champion (models/polaris195_m5005_resnet_c48b4_u.pt)"
echo "     Run #64 = SV-Distilled (models/polaris195_sv1_c48b4_u.pt)"
echo "   (Strict eval-only; test20 40001..=40020 STRICTLY SEALED)"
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

echo "--- [1/1] Champion on UNTOUCHED dev20 30013.. (n=${N_SEEDS}, a=80%, H=8, CVAR=25) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 30013

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #63-GPU COMPLETE ==="
