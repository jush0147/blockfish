#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_GAMES=12
else
  N_GAMES=5
fi

echo "================================================================"
echo " Colab Run #102-GPU (STEP 2: ZERO-ALLOC LUT BC4Pre + --fast fp16 THROUGHPUT!)"
echo "   Run #101 baseline (12 games, 30001..=30012, --fast --dtype fp16):"
echo "     - mean=183.92 (0/12 topout) | Wall=737.5s (61.5s/game = 58.6 games/hr)"
echo "     - Bottleneck: Rust Expand+Spawn+BC4Pre = 4,558.9s (64.3% CPU), GPU idle = 34.3%!"
echo "   Now testing zero-allocation L1-LUT evaluate_linear_board_with_bag_no_pe:"
echo "     - Paired parity & throughput on 30001..=$((30000+N_GAMES)) (exact same seeds!)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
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

echo "--- [1/1] Running ${N_GAMES}-game concurrent parity & throughput (30001..=$((30000+N_GAMES))) ---"
PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 30001 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #102-GPU COMPLETE ==="
