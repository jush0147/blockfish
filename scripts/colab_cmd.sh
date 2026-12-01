#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #35-CPU: [1] BC-4 SO-ISMCTS s=36,000 Deep Scaling"
echo "                        (101..=105, 102015, dev20, & 7 Polaris seeds)"
echo "                    [2] Probe Colab GPU/PyTorch for 2D ConvNet"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/3] Environment probe (GPU / PyTorch) & Release build ---"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "No GPU detected (CPU runtime)"
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())" 2>&1 || true

cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_ismcts --example replay_polaris_seeds

echo "--- [1/3] BC-4 SO-ISMCTS s=36,000 on 101..=105 & 102015 ---"
./target/release/examples/bench_ismcts single_s2400 models/spatial_bc4.txt 5 101 36000
./target/release/examples/bench_ismcts single_s2400 models/spatial_bc4.txt 1 102015 36000

echo "--- [2/3] BC-4 SO-ISMCTS s=36,000 on dev20 (30001..=30020) ---"
./target/release/examples/bench_ismcts single_s2400 models/spatial_bc4.txt 20 30001 36000

echo "--- [3/3] BC-4 SO-ISMCTS s=36,000 on 7 Prefix-Exact Polaris Seeds ---"
./target/release/examples/replay_polaris_seeds --ismcts-json scripts/polaris7_seeds.json models/spatial_bc4.txt 36000

echo "=== Colab Run #35 COMPLETE ==="
