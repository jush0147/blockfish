#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #34-CPU: [1] Deep SO-ISMCTS s=12,000 Scaling (dev20 & 101..=105)"
echo "                        for spatial_m5005_elite.txt & spatial_bc4.txt"
echo "                    [2] Exact 7-Seed Polaris Litmus Test with"
echo "                        BC-4 fullmlp_2stage_w16 (parallel across 8 cores!)"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/2] Building bench_ismcts & replay_polaris_seeds (release) ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_ismcts --example replay_polaris_seeds

echo "--- [1/2] Deep SO-ISMCTS s=12,000 Scaling (m5005_elite & BC-4) ---"
./target/release/examples/bench_ismcts single_s2400 models/spatial_m5005_elite.txt 20 30001 12000
./target/release/examples/bench_ismcts single_s2400 models/spatial_m5005_elite.txt 5 101 12000
./target/release/examples/bench_ismcts single_s2400 models/spatial_bc4.txt 20 30001 12000
./target/release/examples/bench_ismcts single_s2400 models/spatial_bc4.txt 5 101 12000

echo "--- [2/2] Exact 7-Seed Polaris Litmus Test: BC-4 fullmlp_2stage_w16 ---"
./target/release/examples/replay_polaris_seeds --pimc-json scripts/polaris7_seeds.json models/spatial_bc4.txt

echo "=== Colab Run #34-CPU COMPLETE ==="
