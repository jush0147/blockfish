#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
IS_FAST_GPU=0
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  IS_FAST_GPU=1
  N_W1=12
else
  N_W1=5
fi

echo "================================================================"
echo " Colab Run #105-GPU (FULL dev20 PARITY & THROUGHPUT: DISTILLED C=32 B=3 STUDENT!)"
echo "   Checkpoint: models/champ_distill_c32b3_u.pt (319 KB, val_ce=0.8129 vs Champ 0.8103,"
echo "     t_kl=0.0160, t_vmae=0.163, t_top1=95.6%, 635k boards/s on L4 = 5.77x vs eager!)"
echo "   Full LOCKED search: H=8 W=16 B=28 K=56 CVaR=25 alpha=80% + 44B dedup + LUT BC4Pre"
echo "   Paired baselines:"
echo "     - Champion 30001..=30012 (Run #103): mean=183.92 | 578.0s (48.2s/g = 74.7 g/hr)"
echo "     - Champion full dev20 (30001..=30020): mean=184.35 (0/20 topout)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | FastGPU: ${IS_FAST_GPU} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/champ_distill_c32b3_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast --profile &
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

echo "--- [1/2] Wave 1: 30001..=$((30000+N_W1)) (${N_W1} concurrent games, paired vs Champ 183.92 @ 578s) ---"
PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_W1" 30001 2>&1

if [ "$IS_FAST_GPU" -eq 1 ]; then
  echo "--- [2/2] Wave 2: 30013..=30020 (8 concurrent games -> completes FULL 20/20 dev20 vs Champ 184.35!) ---"
  PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 8 30013 2>&1
else
  echo "--- [2/2] T4 GPU detected: skipping Wave 2 to stay within timeout ---"
fi

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #105-GPU COMPLETE ==="
