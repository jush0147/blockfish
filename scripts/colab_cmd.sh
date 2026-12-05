#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #117-GPU (DIRECTION A: 4x4 NESTED LEGAL EXPECTIMAX, ~12m)"
echo "   Model: models/polaris195_m5005_resnet_c48b4_u.pt (Champion UNCHANGED, fp16 --fast)"
echo "   Change: PIMC_NESTED_G=4 (4 outer groups x 4 inner worlds, stratified by outer group)"
echo "     - Outer group g stratifies q[6] (g % bag_n) & first_offs[g]; inner worlds share ONLY"
echo "       exact per-root legally revealed (q[6], spawn_0(root_fp)) and enforce shared m_2"
echo "     - Missing m_2 in world u penalized via heuristic worst_beam_sc[u] + 50 (mitigates"
echo "       survivorship bias, not a formal zero-bias guarantee)"
echo "     - Partial fix: eliminates Strategy Fusion at m_2 only (plies >= 3 still independent)"
echo "   Locked: H=8 W=16 B=28 K=56 CVaR=+25 alpha=80% PIMC_ENDGAME=0"
echo "   Eval: Paired lossless fp16 --fast on 30001..=30012 (n=12)"
echo "         vs Champion baseline: 183.92 (min=175, <=180: 5/12, <=178: 3/12, 0/12 top)"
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

echo "--- [1/1] Paired Legal 8-ply PIMC Eval: 4x4 Nested Legal Expectimax on 30001..=30012 (n=12) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 PIMC_NESTED_G=4 \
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
echo "=== Colab Run #117-GPU COMPLETE ==="
