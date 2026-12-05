#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
fi

echo "================================================================"
echo " Colab Run #107-GPU (EXPAND PROMISING RISK-SEEKING CVaR=-50 TO FULL dev20 + BRACKET CVaR=-100!)"
echo "   Run #106 (T4, 30001..=30006) showed CVaR=-50 BEAT CVaR=+25 on EVERY metric:"
echo "     - CVaR=+25: mean=186.33 | <=180: 1/6 (16.7%) | <=184: 2/6 (33.3%) | top=0/6"
echo "     - CVaR=  0: mean=188.33 | <=180: 0/6 ( 0.0%) | <=184: 0/6 ( 0.0%) | top=0/6"
echo "     - CVaR=-50: mean=185.67 | <=180: 2/6 (33.3%) | <=184: 4/6 (66.7%) | top=0/6 (30005: 188->180!)"
echo "   Expanding CVaR=-50:"
echo "     - L4: 30007..=30020 (14 games -> completes FULL 20/20 dev20!) + CVaR=-100 bracket (30001..=30006)"
echo "     - T4: 30007..=30012 (6 games -> completes 12-seed paired vs CVaR=+25 183.92) + CVaR=-100 (30001..=30006)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 240); do
  [ -S "$SOCK" ] && break
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: resnet_eval_server exited prematurely!"
    exit 1
  fi
  sleep 0.5
done

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [1/2] Expanding CVaR=-50 to 30007..=30020 (14 games -> FULL 20/20 dev20!) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=-50 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 14 30007 2>&1
else
  echo "--- [1/2] Expanding CVaR=-50 to 30007..=30012 (6 games -> completes 12-seed paired!) ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=-50 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 6 30007 2>&1
fi

echo "--- [2/2] Bracketing CVaR=-100 (100% best-25% pure upside) on 30001..=30006 ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=-100 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 6 30001 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #107-GPU COMPLETE ==="
