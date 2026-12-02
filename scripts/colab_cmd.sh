#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #42-GPU (FAST ~11-min run!): 4.1x Data Scaling!"
echo "   124 Polaris (2x train) + 233 m5005 elite (1x train)"
echo "   = 75,649 train / 2,142 Polaris-only val decisions"
echo "   Model: BlockfishResNet C=48 B=4 (210k params, --unified)"
echo "   Saved persistently -> models/polaris_m5005_resnet_c48b4_u.pt"
echo "   Eval: Lockstep beam.rs fullmlp_2stage_w16 (a=65%) on 101..=105 + 102015"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/3] Building & exporting 77k-decision mixed BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal
./target/release/examples/export_polaris_bfds bfds_mix \
  scripts/polaris195_compact.json scripts/m5005_elite_compact.json /tmp/mix_bfds.bin 2

echo "--- [1/3] Training BlockfishResNet C=48 B=4 (--unified, 10 ep, bs=128) ---"
CKPT=models/polaris_m5005_resnet_c48b4_u.pt
python3 scripts/train_resnet.py \
  --data /tmp/mix_bfds.bin \
  --channels 48 --blocks 4 --epochs 10 --batch-size 128 --max-neg 15 \
  --unified --temp 0.35 --lr 0.002 --wd 0.001 --val-weight 0.05 \
  --out "$CKPT"
ls -lh "$CKPT"
git add -f "$CKPT" || true

echo "--- [2/3] Starting GPU Eval Server ($CKPT) ---"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK" /tmp/mix_bfds.bin' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [3/3] Lockstep beam.rs fullmlp_2stage_w16 (a=65%) on 101..=105 + 102015 ---"
echo "  (Baseline BC-4: 101..=105 = 184.20, 102015 = 168)"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=65 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=65 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 1 102015

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #42-GPU COMPLETE (checkpoint persisted at $CKPT) ==="
