#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
echo "================================================================"
echo " Colab Run #104-GPU (STEP 3B: DISTILL CHAMPION C=48 B=4 -> FAST C=32 B=3 STUDENT!)"
echo "   Run #103 locked 1.94x lossless throughput (74.7 games/hr, 12/12 bit-identical 183.92),"
echo "   with GPU Model forward still 67% of wall (387s / 578s @ 227k boards/s)."
echo "   Now distilling Champion (210k params) -> C=32 B=3 (~70k params, ~3x fewer FLOPs):"
echo "     - Dense ALL-move supervision (10.24M boards: KL + 2.0 * SmoothL1(beta=0.25))"
echo "     - Preserves FULL H=8 W=16 B=28 K=56 search with zero width reduction!"
echo "     - Auto-pushes best checkpoint -> models/champ_distill_c32b3_u.pt"
echo "     - Followed by compiled GPU inference micro-benchmark (bench_gpu_infer.py)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

BFDS=/tmp/distill_dagger1.bfds
echo "--- [1/3] Exporting distillation dataset -> $BFDS ---"
./target/release/examples/export_polaris_bfds bfds_hto_dagger \
  scripts/polaris195_compact.json \
  "$BFDS" \
  scripts/polaris771_safe_hto_compact.json:1 \
  scripts/m5005_233_safe_hto_compact.json:2 \
  scripts/champ22_safe_hto_compact.json:4

OUT_CKPT=models/champ_distill_c32b3_u.pt
echo "--- [2/3] Distilling Champion C=48 B=4 -> $OUT_CKPT (C=32 B=3, 6 epochs, auto-push) ---"
python3 scripts/distill_student.py \
  --teacher models/polaris195_m5005_resnet_c48b4_u.pt \
  --data "$BFDS" \
  --channels 32 --blocks 3 \
  --epochs 6 --batch-size 128 --lr 3e-3 --wd 1e-4 \
  --val-weight 2.0 --seed 42 \
  --out "$OUT_CKPT" \
  --git-push-best

ls -lh "$OUT_CKPT"

echo "--- [3/3] Compiled GPU Inference Micro-Benchmark for $OUT_CKPT ---"
VAL_BFDS=/tmp/polaris_val13.bfds
./target/release/examples/export_polaris_bfds bfds_hto_dagger scripts/polaris195_compact.json "$VAL_BFDS"
python3 scripts/bench_gpu_infer.py --ckpt "$OUT_CKPT" --data "$VAL_BFDS" --batch-sizes 8192

echo "=== Colab Run #104-GPU COMPLETE ==="
