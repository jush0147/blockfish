#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #109b (CRN LEGAL FULL-ROLLOUT CALIBRATION AUDIT — FIXED)"
echo "   Fixes: exact per-rollout bag_mask via best_move_with_ctx + exclude rows>16 boards"
echo "   Dataset: data/champ_sv_b02.bin (24 fp16 --fast Champion games, 4174 decs)"
echo "   Part A: High-power BC-4 p=5 legal beam (W=24 MPR=6)"
echo "           N=60 stratified decs (20 Early / 20 Mid / 20 Late) x M=16 CRN worlds"
echo "   Part B: On-policy Champion ResNet p=5 PIMC (W=4 H=6 B=16 K=32 R=8 CVaR=+25 a=80%)"
echo "           Paired subset N=15 decs (5 Early / 5 Mid / 5 Late) x M=8 CRN worlds"
echo "   Goal: Verify whether dV_8ply predicts true CRN legal completion cost gap dC_true"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building cf_rollout_audit ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --example cf_rollout_audit

echo "--- [1/2] Part A: BC-4 p=5 legal beam CRN audit (N=60, M=16) ---"
SV_BIN=data/champ_sv_b02.bin \
  N_DECS=60 M_WORLDS=16 ROLLOUT_BEAM_W=24 ROLLOUT_MPR=6 \
  MIN_REM_G=20 MAX_REM_G=80 AUDIT_SEED=20261204 \
  ./target/release/examples/cf_rollout_audit 2>&1

echo "--- [2/2] Part B: On-policy Champion ResNet CRN cross-check (N=15, M=8) ---"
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
  N_DECS=15 M_WORLDS=8 ROLLOUT_BEAM_W=48 ROLLOUT_MPR=10 \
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
echo "=== Colab Run #109 COMPLETE ==="
