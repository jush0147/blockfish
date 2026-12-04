#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_GAMES=5
else
  N_GAMES=3
fi

echo "================================================================"
echo " Colab Run #100-GPU (GPU INFERENCE MICRO-BENCH + fp16 PARITY + 44B DUP RATE!)"
echo "   1) GPU Inference Micro-Benchmark (scripts/bench_gpu_infer.py) on Champion:"
echo "      fp32/bf16/fp16 x (eager / BN-fold+NHWC / torch.compile reduce-overhead & max-autotune)"
echo "      Reports: boards/s @ B=6144 & 12288 + max|dV| + mean|dV| + Top-1/Top-3 ranking agreement!"
echo "   2) Champion eager --dtype fp16 baseline on 30001..=$((30000+N_GAMES)) with PROFILE_BEAM=1:"
echo "      - Checks fp16 vs Run #99 bf16 (189.20) vs historical T4 fp16 (184.60)!"
echo "      - Measures exact per-ply (p1..p8) cross-world 44-byte record duplicate rate!"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building export_polaris_bfds & bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
VAL_BFDS=/tmp/polaris_val13.bfds
./target/release/examples/export_polaris_bfds bfds_hto_dagger scripts/polaris195_compact.json "$VAL_BFDS"

echo "--- [1/2] Running GPU Inference Micro-Benchmark + Ranking Agreement Audit ---"
python3 scripts/bench_gpu_infer.py --ckpt "$CKPT" --data "$VAL_BFDS" --batch-sizes 6144,12288

echo "--- [2/2] Running Champion --dtype fp16 on 30001..=$((30000+N_GAMES)) (PROFILE_BEAM=1 -> 44B dup rate!) ---"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --profile &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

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
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #100-GPU COMPLETE ==="
