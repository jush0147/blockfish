#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #31-CPU: Flawless_Polaris Jstris Elite Distillation"
echo "                    + 2-Stage FULL-MLP w=16 Validation"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/4] Cloning jstris-replay-reconstructor@35eb0f5 ---"
JRR_DIR="/tmp/jstris-replay-reconstructor"
if [ ! -d "$JRR_DIR" ]; then
  git clone --quiet https://github.com/jush0147/jstris-replay-reconstructor.git "$JRR_DIR"
fi
git -C "$JRR_DIR" checkout --quiet 35eb0f574f327bdd939210157088e146eb7af25b

echo "--- [1/4] Polite Harvest of Flawless_Polaris 100L Replays (<=180 pcs) ---"
POLARIS_DIR="/tmp/polaris_replays"
python3 scripts/fetch_polaris_replays.py \
  --jrr-repo "$JRR_DIR" \
  --out-dir "$POLARIS_DIR" \
  --user Flawless_Polaris \
  --max-replays 300 \
  --max-pieces 180 \
  --delay 0.5 || true

N_REPLAYS=$(find "$POLARIS_DIR" -name "placements.json" | wc -l)
echo "Verified Jstris placements.json count: $N_REPLAYS"

echo "--- [2/4] Building Release Binaries ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example train_jstris_elite --example bench_ismcts --example bench_legal

if [ "$N_REPLAYS" -ge 20 ]; then
  echo "--- [3/4] Distilling $N_REPLAYS Flawless_Polaris Replays -> models/spatial_polaris_elite.txt ---"
  ./target/release/examples/train_jstris_elite \
    "$POLARIS_DIR" models/spatial_polaris_elite.txt models/spatial_bc4.txt 6 1.5e-4 0.50 0.30

  if [ -f "models/spatial_polaris_elite.txt" ]; then
    echo "--- [4/4] Held-Out Validation: spatial_polaris_elite.txt (33-seed SO-ISMCTS + fullmlp_2stage_w16) ---"
    ./target/release/examples/bench_ismcts dag20 models/spatial_polaris_elite.txt 20 30001
    ./target/release/examples/bench_ismcts dag20 models/spatial_polaris_elite.txt 8 20001
    ./target/release/examples/bench_ismcts dag20 models/spatial_polaris_elite.txt 5 101
    ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_polaris_elite.txt fullmlp_2stage_w16 5 101
    ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_polaris_elite.txt fullmlp_2stage_w16 1 102015
  fi
else
  echo "--- [3/4] Fewer than 20 Jstris replays harvested ($N_REPLAYS); running fallback formal fullmlp_2stage_w16 A/B ---"
  ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16 5 101
  ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_m5005_elite.txt fullmlp_2stage_w16 5 101
  ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_m5005_elite.txt fullmlp_2stage_w16 1 102015
fi

echo "=== Colab Run #31-CPU COMPLETE ==="
