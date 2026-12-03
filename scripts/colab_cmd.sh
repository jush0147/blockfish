#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
if [ "$NCORES" -le 4 ]; then
  ROLL_SEEDS=8
  ROLL_G=6
  ROLL_BEAM=3
  ROLL_KR=6
  ROLL_THR=4
  EVAL_N=10
else
  ROLL_SEEDS=12
  ROLL_G=8
  ROLL_BEAM=4
  ROLL_KR=8
  ROLL_THR=8
  EVAL_N=20
fi

echo "================================================================"
echo " Colab Run #74-GPU (KL-ANCHORED AWR / ReST-EM ROUND 1 ~8-10 min!)"
echo "   Off-policy-valid AWR: w = exp(A / beta), native temp=0.35, freeze_bn=True"
echo "   Auto-adapted for ${NCORES} cores: ${ROLL_SEEDS} seeds x G=${ROLL_G} = $((ROLL_SEEDS*ROLL_G)) D=3 rollouts (W=${ROLL_BEAM}, kr=${ROLL_KR})"
echo "   Eval: D=3 W=4 kr=8 on 30001..=$((30000+EVAL_N)) (Champion Run #72: 30001..10=236.50, dev20=232.60)"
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
OUT_CKPT=models/polaris195_awr1_c48b4_u.pt
AWR_BIN=/tmp/awr_r1.bin
SOCK=/tmp/beam_resnet.sock

echo "--- [2/5] Collecting $((ROLL_SEEDS*ROLL_G)) paired-seed D=3 rollouts (500001..=$((500000+ROLL_SEEDS)) x G=${ROLL_G}, T=0.15, a=80%) ---"
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$INIT_CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 500001 --n-seeds "$ROLL_SEEDS" --group-size "$ROLL_G" \
  --depth 3 --beam "$ROLL_BEAM" --top-roots "$ROLL_KR" --temp 0.15 \
  --alpha 80 --bc4-model models/spatial_bc4.txt --threads "$ROLL_THR" \
  --dump-bin "$AWR_BIN"

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
rm -f "$SOCK"
ls -lh "$AWR_BIN"

echo "--- [3/5] Training Off-Policy KL-Anchored AWR ResNet -> $OUT_CKPT ---"
python3 scripts/train_grpo_resnet.py \
  --mode awr \
  --init-ckpt "$INIT_CKPT" \
  --grpo-bin "$AWR_BIN" \
  --anchor-bfds "$ANCHOR_BFDS" \
  --awr-beta 1.0 \
  --awr-wmax 5.0 \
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
  git commit -m "model(rl): persist polaris195_awr1_c48b4_u.pt from Colab Run #74 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_CKPT" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

echo "--- [5/5] Fast D=3 W=4 kr=8 eval on 30001..=$((30000+EVAL_N)): AWR-1 vs Champion ---"
python3 scripts/resnet_eval_server.py --ckpt "$OUT_CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

./target/release/examples/grpo_rollout \
  --sock "$SOCK" --seed-start 30001 --n-seeds "$EVAL_N" --group-size 1 \
  --depth 3 --beam 4 --top-roots 8 --temp 0.0 \
  --alpha 80 --bc4-model models/spatial_bc4.txt --threads "$ROLL_THR"

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #74-GPU COMPLETE ==="
