#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #32-CPU: Direct End-to-End 2-Stage FULL-MLP PIMC ES"
echo "                    (opt_pimc v2: 17 dense incl. rem_garbage + 32 w3,"
echo "                     2-Stage k=28 speedup, 10 gens -> models/spatial_pimc_es3.txt)"
echo "                    + Strict Held-Out fullmlp_2stage_w16 (101..=105 & 102015)"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Building opt_pimc & bench_legal (release) ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example opt_pimc --example bench_legal

echo "--- [1/3] Running Direct End-to-End 2-Stage FULL-MLP ES (opt_pimc v2) ---"
./target/release/examples/opt_pimc \
  --init models/spatial_bc4.txt \
  --out models/spatial_pimc_es3.txt \
  --gens 10 \
  --pairs 4 \
  --batch-seeds 8 \
  --val-seeds 16 \
  --worlds 6 \
  --width 14 \
  --roots 8 \
  --sigma-lin 0.04 \
  --sigma-w3 0.015 \
  --lr 0.015 \
  --max-secs 2700

echo "--- [2/3] Formal fullmlp_2stage_w16 Held-Out Evaluation (101..=105 & 102015) ---"
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_pimc_es3.txt fullmlp_2stage_w16 5 101
./target/release/examples/bench_legal wg5_lin_sweep models/spatial_pimc_es3.txt fullmlp_2stage_w16 1 102015

echo "=== Colab Run #32-CPU COMPLETE ==="
