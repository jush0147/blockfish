#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_CONC=8
else
  N_CONC=4
fi

echo "================================================================"
echo " Colab Run #99-GPU (FULL END-TO-END THROUGHPUT PROFILING OF CHAMPION!)"
echo "   Quantifying every stage (Rust pgen / Expand+BC4Pre / Sort+Dedup / Pack / IPC /"
echo "   Stage2 BC4+Blend / Server concat / H2D / GPUUnpacker / Model fwd / D2H / Idle):"
echo "     1) Single-game profile (1 game, seed 30001) — pure per-move latency breakdown"
echo "     2) Multi-game throughput profile (${N_CONC} concurrent games, 30001..$((30000+N_CONC)))"
echo "   Model: Champion (models/polaris195_m5005_resnet_c48b4_u.pt), LOCKED H=8 W=16 B=28 K=56"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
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

run_profiled() {
  local LABEL="$1"
  local N_GAMES="$2"
  echo "================================================================"
  echo "--- [${LABEL}] Starting profiled server + ${N_GAMES} games (30001..=$((30000+N_GAMES))) ---"
  rm -f "$SOCK"
  python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --profile &
  local SRV_PID=$!
  for _ in $(seq 1 40); do
    [ -S "$SOCK" ] && break
    sleep 0.5
  done
  PROFILE_BEAM=1 RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 30001 2>&1
  shutdown_server
  wait $SRV_PID 2>/dev/null || true
}

run_profiled "1/2: SINGLE-GAME LATENCY PROFILE" 1
run_profiled "2/2: MULTI-GAME THROUGHPUT PROFILE (${N_CONC}x)" "$N_CONC"

echo "=== Colab Run #99-GPU COMPLETE ==="
