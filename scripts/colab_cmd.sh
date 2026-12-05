#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #118-GPU (DIRECTION A CONTROL: 4x4 WORLDS, NO SHARED M2, ~10m)"
echo "   Model: models/polaris195_m5005_resnet_c48b4_u.pt (Champion UNCHANGED, fp16 --fast)"
echo "   Control: PIMC_NESTED_G=4 PIMC_NESTED_NO_SHARE=1"
echo "     - Exact same 4x4 nested world sampling (world_qs + per-root s0_exact slot_holes) as Run #117"
echo "     - Disables step-1 m_2 sync pruning and final shared m_2 aggregation"
echo "     - Cleanly separates: (1) 4x4 sampling structure effect vs Champion (183.92)"
echo "                          (2) shared m_2 decision effect vs Run #117 (190.33)"
echo "   Locked: H=8 W=16 B=28 K=56 CVaR=+25 alpha=80% PIMC_ENDGAME=0"
echo "   Eval: Paired lossless fp16 --fast on 30001..=30012 (n=12)"
echo "         vs Champion: 183.92 | vs Run #117 (4x4 + shared m_2): 190.33"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT="models/polaris195_m5005_resnet_c48b4_u.pt"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 300); do
  [ -S "$SOCK" ] && break
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: resnet_eval_server exited prematurely!"
    exit 1
  fi
  sleep 0.5
done

echo "--- [1/1] Paired Legal 8-ply PIMC Control: 4x4 Worlds + NO Shared m_2 on 30001..=30012 (n=12) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  PIMC_NESTED_G=4 PIMC_NESTED_NO_SHARE=1 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 12 30001 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #118-GPU COMPLETE ==="
