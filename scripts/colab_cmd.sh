#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #73-GPU (GRPO RL ROUND 1: COLLECT + TRAIN + D=3 EVAL ~10.5 min!)"
echo "   1. Export bfds_mix3 supervised anchor (/tmp/polaris195_m5005_bfds.bin)"
echo "   2. Collect 96 paired-seed D=3 W=4 kr=8 rollouts (500001..=500012 x G=8, T=0.15, a=80%)"
echo "   3. Train models/polaris195_grpo1_c48b4_u.pt (KL-anchored GRPO, freeze_bn=True, val_w=0.0)"
echo "   4. Persist checkpoint to git + fast D=3 dev20 (30001..=30020) vs Champion 232.60"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/5] Building grpo_rollout & export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example grpo_rollout --example export_polaris_bfds

echo "--- [1/5] Exporting bfds_mix3 supervised anchor ---"
ANCHOR_BFDS=/tmp/polaris195_m5005_bfds.bin
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  "$ANCHOR_BFDS"
ls -lh "$ANCHOR_BFDS"

INIT_CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
OUT_CKPT=models/polaris195_grpo1_c48b4_u.pt
GRPO_BIN=/tmp/grpo_r1.bin
SOCK=/tmp/beam_resnet.sock

echo "--- [2/5] Collecting 96 paired-seed D=3 rollouts (500001..=500012 x G=8, T=0.15, a=80%) ---"
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$INIT_CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 500001 --n-seeds 12 --group-size 8 \
  --depth 3 --beam 4 --top-roots 8 --temp 0.15 \
  --alpha 80 --bc4-model models/spatial_bc4.txt --threads 8 \
  --dump-bin "$GRPO_BIN"

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
rm -f "$SOCK"
ls -lh "$GRPO_BIN"

echo "--- [3/5] Training KL-Anchored GRPO ResNet -> $OUT_CKPT ---"
python3 scripts/train_grpo_resnet.py \
  --init-ckpt "$INIT_CKPT" \
  --grpo-bin "$GRPO_BIN" \
  --anchor-bfds "$ANCHOR_BFDS" \
  --rollout-temp 0.35 \
  --clip-eps 0.20 \
  --kl-beta 0.25 \
  --val-w 0.0 \
  --anchor-w 0.50 \
  --epochs 3 \
  --batch-size 64 \
  --lr 8e-5 \
  --out "$OUT_CKPT"
ls -lh "$OUT_CKPT"

echo "--- [4/5] Persisting $OUT_CKPT to git ---"
git add -f "$OUT_CKPT"
if ! git diff --cached --quiet; then
  git commit -m "model(rl): persist polaris195_grpo1_c48b4_u.pt from Colab Run #73 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_CKPT" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

echo "--- [5/5] Fast D=3 dev20 (30001..=30020) eval: GRPO-1 vs Champion (232.60) ---"
python3 scripts/resnet_eval_server.py --ckpt "$OUT_CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 30001 --n-seeds 20 --group-size 1 \
  --depth 3 --beam 4 --top-roots 8 --temp 0.0 \
  --alpha 80 --bc4-model models/spatial_bc4.txt --threads 8

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #73-GPU COMPLETE ==="
