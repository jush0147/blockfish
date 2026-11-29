#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #31-CPU: Formal 2-Stage FULL-MLP w=16 A/B"
echo "                    BC-4 vs spatial_m5005_elite vs Ensemble(BC-4+Elite)"
echo "                    Strict Held-Out 101..=105 & PB Anchor 102015"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/4] Running library unit tests ---"
cargo test --lib --manifest-path blockfish-engine/Cargo.toml --features block-stacker

echo "--- [1/4] Building bench_legal (release) ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker --example bench_legal

echo "--- [2/4] BC-4 formal fullmlp_2stage_w16 (101..=105 & 102015) ---"
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16 5 101
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16 1 102015

echo "--- [3/4] spatial_m5005_elite formal fullmlp_2stage_w16 (101..=105 & 102015) ---"
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_m5005_elite.txt fullmlp_2stage_w16 5 101
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_m5005_elite.txt fullmlp_2stage_w16 1 102015

echo "--- [4/4] Ensemble(BC-4 + spatial_m5005_elite) formal fullmlp_2stage_w16 (101..=105 & 102015) ---"
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_ens2 5 101
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_ens2 1 102015

echo "=== Colab Run #31-CPU COMPLETE ==="
