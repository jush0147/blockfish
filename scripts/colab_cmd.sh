#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " Colab Run #39-GPU: TRUE Bounded Residual 2D FiLM+SE ResNet"
echo "                    V_hyb(s') = V_bc4(s') + 3.0*tanh(ResNet/3.0)"
echo "                    (Zero scale double-counting, init delta=0)"
echo "                    Persistently saved -> models/hybrid_resnet_polaris_c32b3.pt"
echo "                    + Strict Paired A/B (delta_w=0.0 vs 1.0) in"
echo "                      greedy (101..=110) & pimc_v2 full-mlp (101..=105)"
echo "                    (test20 40001..=40020 STRICTLY SEALED)"
echo " Cores: $(nproc) | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/4] Building export_polaris_bfds & eval_resnet + exporting BFDS0002 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example eval_resnet
./target/release/examples/export_polaris_bfds bfds2 scripts/polaris195_compact.json /tmp/polaris_bfds2.bin models/spatial_bc4.txt

echo "--- [1/4] Training TRUE Bounded Residual BlockfishHybridResNet (C=32 B=3, 12 ep) ---"
CKPT=models/hybrid_resnet_polaris_c32b3.pt
python3 scripts/train_hybrid_resnet.py \
  --data /tmp/polaris_bfds2.bin \
  --channels 32 --blocks 3 --epochs 12 --batch-size 64 --max-neg 15 \
  --max-delta 3.0 --temp 0.35 --lr 0.0015 --wd 0.001 --val-weight 0.05 --reg-weight 0.05 \
  --out "$CKPT"
ls -lh "$CKPT"

echo "--- [2/4] Starting Persistent GPU Eval Server ($CKPT) ---"
SOCK=/tmp/polaris_hybrid.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK" /tmp/polaris_bfds2.bin' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [3/4] Strict Paired 1-Ply Greedy A/B (101..=110): BC-4 vs BC-4+2D_Res ---"
./target/release/examples/eval_resnet --mode greedy --sock "$SOCK" --seed-start 101 --n-seeds 10 \
  --hybrid-model models/spatial_bc4.txt --delta-w 0.0
./target/release/examples/eval_resnet --mode greedy --sock "$SOCK" --seed-start 101 --n-seeds 10 \
  --hybrid-model models/spatial_bc4.txt --delta-w 1.0

echo "--- [4/4] Strict Paired pimc_v2 (FULL-MLP internal + GPU leaf residual, 101..=105) ---"
./target/release/examples/eval_resnet --mode pimc_v2 --full-mlp-internal --sock "$SOCK" \
  --seed-start 101 --n-seeds 5 --worlds 16 --horizon 8 --beam 28 --top-roots 12 --leaf-top 4 --cvar 25 \
  --hybrid-model models/spatial_bc4.txt --delta-w 0.0
./target/release/examples/eval_resnet --mode pimc_v2 --full-mlp-internal --sock "$SOCK" \
  --seed-start 101 --n-seeds 5 --worlds 16 --horizon 8 --beam 28 --top-roots 12 --leaf-top 4 --cvar 25 \
  --hybrid-model models/spatial_bc4.txt --delta-w 1.0

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #39-GPU COMPLETE (checkpoint persisted at $CKPT) ==="
