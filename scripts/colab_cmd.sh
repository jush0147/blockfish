#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #76-GPU (TRAIN-ONLY: DIVERSE CHAMPION ENSEMBLE MEMBERS ~6-9 min!)"
echo "   Run #75 falsified D=3 AWR-1 (186.30 vs Champion 182.70 across 10 paired seeds):"
echo "   imitating 240-piece D=3 rollouts diluted 184-piece 8-ply sharpness."
echo "   Pivoting to High-Quality Elite Ensemble + Polaris-Heavy Sharpening:"
echo "   1. Model B: polaris195_m5005_s202_c48b4_u.pt (exact Champion recipe, seed=202, rep=2)"
echo "   2. Model C: polaris195_rep4_s303_c48b4_u.pt (77% Polaris / 23% m5005, seed=303, rep=4)"
echo "   3. Persist both to git for Run #77 3-model ensemble 8-ply beam.rs A/B!"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/4] Building export_polaris_bfds ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds

echo "--- [1/4] Exporting bfds_mix3 (rep=2 and rep=4) ---"
BFDS_REP2=/tmp/polaris195_m5005_rep2.bin
BFDS_REP4=/tmp/polaris195_m5005_rep4.bin
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  "$BFDS_REP2" 2
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  "$BFDS_REP4" 4
ls -lh "$BFDS_REP2" "$BFDS_REP4"

OUT_B=models/polaris195_m5005_s202_c48b4_u.pt
OUT_C=models/polaris195_rep4_s303_c48b4_u.pt

echo "--- [2/4] Training Model B (seed=202, rep=2, C=48 B=4, unified temp=0.35) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_REP2" \
  --channels 48 --blocks 4 --epochs 8 --batch-size 64 \
  --lr 2e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 202 \
  --out "$OUT_B"
ls -lh "$OUT_B"

echo "--- [3/4] Training Model C (seed=303, rep=4 Polaris-heavy, C=48 B=4, unified temp=0.35) ---"
python3 scripts/train_resnet.py \
  --data "$BFDS_REP4" \
  --channels 48 --blocks 4 --epochs 8 --batch-size 64 \
  --lr 2e-3 --wd 1e-4 --val-weight 0.02 --max-neg 0 \
  --unified --temp 0.35 --seed 303 \
  --out "$OUT_C"
ls -lh "$OUT_C"

echo "--- [4/4] Persisting Model B & Model C to git ---"
git add -f "$OUT_B" "$OUT_C"
if ! git diff --cached --quiet; then
  git commit -m "model(ensemble): persist s202 (rep=2) and rep4_s303 (Polaris-heavy) from Colab Run #76 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_B $OUT_C" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

echo "=== Colab Run #76-GPU COMPLETE ==="
