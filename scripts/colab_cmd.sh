#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_CONC=12
else
  N_CONC=4
fi

echo "================================================================"
echo " Colab Run #101-GPU (DEPLOY & VERIFY --fast: fp16 + BN-FOLD + NHWC + torch.compile!)"
echo "   Run #100 proved:"
echo "     - fp16 restores 100% BIT-IDENTICAL Champion 30001..=30005 = 184.60 [183,184,180,188,188]!"
echo "     - fp16 + BN-fold + NHWC + torch.compile = 267k boards/s (2.42x faster GPU forward!)"
echo "   This run verifies BOTH accuracy AND real end-to-end throughput:"
echo "     1) Compiled eval_m parity check (e661a44 fixed bench_gpu_infer.py) on all 2,142 val13 decs"
echo "     2) Paired 5-game gameplay parity on 30001..=30005 (--fast --dtype fp16 vs 184.60 eager)"
echo "     3) ${N_CONC}-game concurrent throughput profile (target: ~32-40s/game = 90-110+ games/hr on L4!)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds & bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
VAL_BFDS=/tmp/polaris_val13.bfds
./target/release/examples/export_polaris_bfds bfds_hto_dagger scripts/polaris195_compact.json "$VAL_BFDS"

echo "--- [1/3] Compiled eval_m exact parity check (val13, 97,832 moves) ---"
python3 scripts/bench_gpu_infer.py --ckpt "$CKPT" --data "$VAL_BFDS" --batch-sizes 8192

SOCK=/tmp/beam_resnet.sock
shutdown_server() {
  python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
}

start_fast_server() {
  rm -f "$SOCK"
  python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast --profile &
  SRV_PID=$!
  for _ in $(seq 1 240); do
    [ -S "$SOCK" ] && return 0
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "ERROR: resnet_eval_server exited prematurely!"
      return 1
    fi
    sleep 0.5
  done
  echo "ERROR: timed out waiting for $SOCK"
  return 1
}

echo "--- [2/3] Paired 5-game gameplay parity: 30001..=30005 (--fast --dtype fp16 vs 184.60 eager) ---"
start_fast_server
PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30001 2>&1
shutdown_server
wait "$SRV_PID" 2>/dev/null || true

if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  echo "--- [3/3] 12-game concurrent throughput profile (30001..=30012, --fast --dtype fp16) ---"
  start_fast_server
  PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_CONC" 30001 2>&1
  shutdown_server
  wait "$SRV_PID" 2>/dev/null || true
else
  echo "--- [3/3] T4 GPU detected: skipping 12-game wave to stay well within timeout ---"
fi

echo "=== Colab Run #101-GPU COMPLETE ==="
