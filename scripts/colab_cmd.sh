#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
if [ "$NCORES" -ge 12 ]; then
  N_DECS=150
elif [ "$NCORES" -ge 8 ]; then
  N_DECS=100
else
  N_DECS=60
fi

echo "================================================================"
echo " Colab Run #111 (COLLECT TRUE CRN ROLLOUT COUNTERFACTUAL DATASET BFCF0001)"
echo "   Rollout Policy: Verified BC-4 p=5 legal beam (W=16 MPR=4, ~1.97 pcs/g, 0% topout)"
echo "   Integrity: exact per-rollout bag_mask via best_move_with_ctx + rows<=16 intact"
echo "   Sampling: HIGH_LEVERAGE=1 (40% both_zds / 35% ds_tradeoff / 25% close_r2)"
echo "   Budget: N_DECS=${N_DECS} x M=8 CRN worlds x 2 cands (~11-12 min on ${NCORES} cores)"
echo "   Output: data/champ_cf_b01.bin (BFCF0001, persisted to git for Run #112 training)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building cf_rollout_audit ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --example cf_rollout_audit

mkdir -p data
OUT_CF=data/champ_cf_b01.bin
echo "--- [1/2] Collecting ${N_DECS} high-leverage CRN counterfactual pairs -> $OUT_CF ---"
SV_BIN=data/champ_sv_b02.bin \
  HIGH_LEVERAGE=1 DUMP_CF_BIN="$OUT_CF" \
  N_DECS="$N_DECS" M_WORLDS=8 ROLLOUT_BEAM_W=16 ROLLOUT_MPR=4 \
  MIN_REM_G=15 MAX_REM_G=80 AUDIT_SEED=20261205 \
  ./target/release/examples/cf_rollout_audit 2>&1

ls -lh "$OUT_CF"

echo "--- [2/2] Persisting $OUT_CF to git ---"
git add -f "$OUT_CF"
if ! git diff --cached --quiet; then
  git commit -m "data(cf): persist ${N_DECS} high-leverage BC-4 CRN counterfactual pairs (M=8) from Run #111 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_CF" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi
echo "=== Colab Run #111 COMPLETE ==="
