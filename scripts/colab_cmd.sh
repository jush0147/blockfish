#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #66-GPU (SINGLE-VARIABLE VERIFICATION ~14 min!): PIMC_K=160!"
echo "   Run #65 BREAKTHROUGH on 30013..=30017 (n=5):"
echo "     k=56 : 189.80 [190, 195, 185, 193, 186] (cov=34.8, cov_nxt=18.6%)"
echo "     k=160: 186.80 [187, 192, 176, 195, 184] (cov=28.8, cov_nxt=16.2%, -3.00 pcs, 4W/1L!)"
echo "   Now: Verify PIMC_K=160 on 101..=104 (n=4, safe ~14 min)"
echo "     Paired Champion k=56 baseline on 101..=104: 180.50 [175, 182, 182, 183]"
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

if [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

echo "--- [1/1] Single-variable verification: PIMC_K=160 on 101.. (n=${N_SEEDS}) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_K=160 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 101

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #66-GPU COMPLETE ==="
