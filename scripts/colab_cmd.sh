#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #58-GPU (GEN-2 EXPERT ITERATION SELF-PLAY + <=161 HUNT!)"
echo "   Champion: models/polaris195_m5005_resnet_c48b4_u.pt (C=48 B=4, a=80%, H=8, CVAR=25)"
echo "   Fresh training seeds: 200001.. (disjoint from dev20 & sealed test20!)"
echo "   Dumps exact CompactGame JSON -> data/champ_selfplay_b01.json"
echo "   (Strict 1 wave <= 13 min, explicit git push status check)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

CKPT=models/polaris195_m5005_resnet_c48b4_u.pt
ls -lh "$CKPT"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

if [ "$NCORES" -ge 8 ]; then
  N_SEEDS=8
elif [ "$NCORES" -ge 4 ]; then
  N_SEEDS=4
else
  N_SEEDS=2
fi

OUT_JSON=data/champ_selfplay_b01.json
echo "--- [1/2] Champion self-play batch 1: seeds 200001.. (n=${N_SEEDS}, strictly 1 wave) ---"
DUMP_COMPACT_JSON="$OUT_JSON" RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 200001

echo "--- [2/2] Persisting self-play batch ($OUT_JSON) with verified push ---"
ls -lh "$OUT_JSON"
git add -f "$OUT_JSON"
if git commit -m "data(selfplay): save Champion Gen-1 self-play batch 1 (seeds 200001.., n=${N_SEEDS}) [skip ci]"; then
  if git pull --rebase origin HEAD && git push origin HEAD; then
    echo "PUSH STATUS: SUCCESS ($OUT_JSON persisted to GitHub)"
  else
    echo "PUSH STATUS: DIRECT PUSH FAILED (worker will retry on exit)"
  fi
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #58-GPU COMPLETE ==="
