#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #60-GPU (8-PLY SEARCH-VALUE DISTILLATION DATA GEN!)"
echo "   Run #59 proved sharp U-curve optimum at H=8:"
echo "     H=5: 191.40 | H=6: 187.80 | H=8: 180.80 | H=10: 186.80"
echo "   Now: Dump BOTH CompactGame JSON + BFSV0001 8-ply PIMC Search Values"
echo "        (last_pimc_reranked: ALL K<=12 competitive root moves + V_search!)"
echo "   Champion: models/polaris195_m5005_resnet_c48b4_u.pt (a=80%, H=8, CVAR=25)"
echo "   Fresh training seeds: 200009.. (strictly disjoint from dev20 & test20)"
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

OUT_JSON=data/champ_selfplay_b02.json
OUT_SV=data/champ_sv_b01.bin
echo "--- [1/2] Champion self-play + BFSV0001 dump: seeds 200009.. (n=${N_SEEDS}) ---"
DUMP_COMPACT_JSON="$OUT_JSON" DUMP_SV_BIN="$OUT_SV" \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_SEEDS" 200009

echo "--- [2/2] Persisting self-play JSON + BFSV0001 binary with verified push ---"
ls -lh "$OUT_JSON" "$OUT_SV"
git add -f "$OUT_JSON" "$OUT_SV"
if git commit -m "data(sv): save Champion self-play b02 + BFSV0001 8-ply search-value distillation batch 1 [skip ci]"; then
  if git pull --rebase origin HEAD && git push origin HEAD; then
    echo "PUSH STATUS: SUCCESS ($OUT_JSON & $OUT_SV persisted to GitHub)"
  else
    echo "PUSH STATUS: DIRECT PUSH FAILED (worker will retry on exit)"
  fi
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #60-GPU COMPLETE ==="
