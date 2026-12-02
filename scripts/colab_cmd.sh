#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #50-GPU (~12 min on L4!): POST-SPAWN PURE STATE VALUE!"
echo "   Fix train/inference distribution shift between BFDS & beam.rs:"
echo "     - Train on 100% POST-SPAWN legal CRN g4/g9 boards (bfds_mix3_post)"
echo "     - Zero 1-ply (lines, ds) shortcut at BOTH train & beam.rs inference"
echo "     - Higher value calibration weight (--val-weight 0.20)"
echo "   Exact same architecture as our 180.80 champion (C=48 B=4, no HFlip)"
echo "   Persistently saved -> models/polaris195_m5005_postspawn_c48b4_u.pt"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/3] Building & exporting 101k POST-SPAWN BFDS0001 ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal
./target/release/examples/export_polaris_bfds bfds_mix3_post \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  /tmp/mix3_post.bin 2

echo "--- [1/3] Training Post-Spawn Pure-State BlockfishResNet C=48 B=4 (9 ep, vw=0.20) ---"
CKPT=models/polaris195_m5005_postspawn_c48b4_u.pt
python3 scripts/train_resnet.py \
  --data /tmp/mix3_post.bin \
  --channels 48 --blocks 4 --epochs 9 --batch-size 128 --max-neg 15 \
  --unified --temp 0.35 --lr 0.002 --wd 0.001 --val-weight 0.20 \
  --out "$CKPT"
ls -lh "$CKPT"
git add -f "$CKPT" || true

echo "--- [2/3] Starting GPU Eval Server ($CKPT) ---"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK" /tmp/mix3_post.bin' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

if [ "$NCORES" -ge 5 ]; then
  N_SEEDS=5
elif [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

echo "--- [3/3] Lockstep beam.rs fullmlp_2stage_w16 (a=80%, RESNET_NO_TRANS=1) on 101.. (n=${N_SEEDS}) ---"
echo "  Baselines on 101..=105: BC-4=184.20 | Pre-Spawn C=48=180.80 | C=64+HFlip=183.20"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 RESNET_NO_TRANS=1 ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 101

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #50-GPU COMPLETE (checkpoint persisted at $CKPT) ==="
