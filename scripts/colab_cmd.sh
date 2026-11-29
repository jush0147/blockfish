#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #33-CPU: 195-Game Superhuman Polaris Distillation"
echo "                    (models/spatial_polaris195_bc.txt, 32,110 moves,"
echo "                     strict 175-train / 20-val game split)"
echo "                    [1] 33-Seed SO-ISMCTS s=2400 + dev20@s4800"
echo "                    [2] Formal fullmlp_2stage_w16 (101..=105 & 102015)"
echo "                    [3] Ensemble(BC-4 + polaris195_bc) fullmlp_2stage_w16"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building bench_ismcts & bench_legal (release) ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_ismcts --example bench_legal

echo "--- [1/3] 33-Seed Held-Out SO-ISMCTS s=2400 & dev20@s4800 (spatial_polaris195_bc.txt) ---"
./target/release/examples/bench_ismcts single_s2400 models/spatial_polaris195_bc.txt 20 30001 2400
./target/release/examples/bench_ismcts single_s2400 models/spatial_polaris195_bc.txt 5 101 2400
./target/release/examples/bench_ismcts single_s2400 models/spatial_polaris195_bc.txt 8 20001 2400
./target/release/examples/bench_ismcts single_s2400 models/spatial_polaris195_bc.txt 20 30001 4800

echo "--- [2/3] Formal fullmlp_2stage_w16 Held-Out Evaluation: spatial_polaris195_bc.txt ---"
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_polaris195_bc.txt fullmlp_2stage_w16 5 101
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_polaris195_bc.txt fullmlp_2stage_w16 1 102015

echo "--- [3/3] Formal fullmlp_2stage_w16 Ensemble(BC-4 + spatial_polaris195_bc.txt) ---"
ENS2_MODEL=models/spatial_polaris195_bc.txt ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_ens2 5 101
ENS2_MODEL=models/spatial_polaris195_bc.txt ./target/release/examples/bench_legal wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_ens2 1 102015

echo "=== Colab Run #33-CPU COMPLETE ==="
