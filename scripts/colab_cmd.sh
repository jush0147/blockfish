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
echo " Colab Run #95-GPU (SEARCH DEPTH/WIDTH CEILING TEST: H=10, B=40, K=80!)"
echo "   Directly measuring search-scaling headroom on Champion (models/polaris195_m5005_resnet_c48b4_u.pt):"
echo "     - Baseline (H=8, W=16, B=28, K=56): 30001..=30005 = 184.60 [183, 184, 180, 188, 188]"
echo "     - Test     (H=10, W=16, B=40, K=80): ~1.79x ResNet evals/move -> 4 plies beyond Next-5!"
echo "     - Seeds: 30001..=$((30000+N_GAMES)) (L4: 5 games ~15m, T4: 3 games ~14m)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/1] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/1] 10-ply wider beam.rs paired A/B: 30001..=$((30000+N_GAMES)) (H=10, W=16, B=40, K=80) ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=10 PIMC_W=16 PIMC_B=40 PIMC_K=80 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 30001

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #95-GPU COMPLETE ==="
