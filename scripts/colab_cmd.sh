#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #109d (CRN LEGAL FULL-ROLLOUT CALIBRATION AUDIT — ~14m)"
echo "   Fixes: exact per-rollout bag_mask + exclude rows>16 + (dec,world) task parallel"
echo "   Part 1 (CPU, ~7m on 12c): BC-4 p=5 legal beam (W=16 MPR=4, ~1.97 pcs/g, 0% topout)"
echo "                             N=36 stratified decs (12 Early / 12 Mid / 12 Late) x M=12 CRN worlds"
echo "   Part 2 (GPU, ~6-8m L4):   On-policy Champion ResNet p=5 PIMC (W=4 H=6 B=12 K=24 R=6 CVaR=+25 a=80%)"
echo "                             Paired subset N=9 decs (3 Early / 3 Mid / 3 Late) x M=4 CRN worlds"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building cf_rollout_audit ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --example cf_rollout_audit

echo "--- [1/2] Part 1 (CPU): BC-4 p=5 legal beam CRN audit (N=36, M=12, W=16 MPR=4) ---"
SV_BIN=data/champ_sv_b02.bin \
  N_DECS=36 M_WORLDS=12 ROLLOUT_BEAM_W=16 ROLLOUT_MPR=4 \
  MIN_REM_G=20 MAX_REM_G=80 AUDIT_SEED=20261204 \
  ./target/release/examples/cf_rollout_audit 2>&1

echo "--- [2/2] Part 2 (GPU): On-policy Champion ResNet CRN cross-check (N=9, M=4) ---"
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
  N_DECS=9 M_WORLDS=4 ROLLOUT_BEAM_W=32 ROLLOUT_MPR=8 \
  MIN_REM_G=20 MAX_REM_G=80 AUDIT_SEED=20261204 \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 \
  PIMC_W=4 PIMC_H=6 PIMC_B=12 PIMC_K=24 PIMC_ROOTS=6 \
  ./target/release/examples/cf_rollout_audit 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true

echo "=== Colab Run #109d COMPLETE ==="
