#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #109c (CRN LEGAL FULL-ROLLOUT CALIBRATION AUDIT — FAST ~18m)"
echo "   Fixes: exact per-rollout bag_mask via best_move_with_ctx + exclude rows>16 boards"
echo "   Budgeted for 8-core Colab L4 (~18 min total, GPU active first):"
echo "   Part 1 (GPU): On-policy Champion ResNet p=5 PIMC (W=4 H=6 B=16 K=32 R=8 CVaR=+25 a=80%)"
echo "                 N=12 stratified decs (4 Early / 4 Mid / 4 Late) x M=6 CRN worlds (~8-9m)"
echo "   Part 2 (CPU): BC-4 p=5 legal beam (W=16 MPR=4, ~1.97 pcs/g, 0% topout)"
echo "                 N=30 stratified decs (10 Early / 10 Mid / 10 Late) x M=12 CRN worlds (~9-10m)"
echo "   (Part 1 is an exact paired subset of Part 2 on the first 6 CRN worlds)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building cf_rollout_audit ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --example cf_rollout_audit

echo "--- [1/2] Part 1 (GPU): On-policy Champion ResNet CRN audit (N=12, M=6) ---"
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

SV_BIN=data/champ_sv_b02.bin \
  N_DECS=12 M_WORLDS=6 ROLLOUT_BEAM_W=48 ROLLOUT_MPR=10 \
  MIN_REM_G=20 MAX_REM_G=80 AUDIT_SEED=20261204 \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 \
  PIMC_W=4 PIMC_H=6 PIMC_B=16 PIMC_K=32 PIMC_ROOTS=8 \
  ./target/release/examples/cf_rollout_audit 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true

echo "--- [2/2] Part 2 (CPU): BC-4 p=5 legal beam CRN audit (N=30, M=12, W=16 MPR=4) ---"
SV_BIN=data/champ_sv_b02.bin \
  N_DECS=30 M_WORLDS=12 ROLLOUT_BEAM_W=16 ROLLOUT_MPR=4 \
  MIN_REM_G=20 MAX_REM_G=80 AUDIT_SEED=20261204 \
  ./target/release/examples/cf_rollout_audit 2>&1

echo "=== Colab Run #109c COMPLETE ==="
