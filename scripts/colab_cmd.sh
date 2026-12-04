#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
if echo "$GPU_NAME" | grep -qiE "L4|A100|H100"; then
  N_GAMES=12
else
  N_GAMES=6
fi

echo "================================================================"
echo " Colab Run #89-GPU (ON-POLICY 8-PLY CHAMPION SELF-PLAY FOR SAFE-HTO DAGGER!)"
echo "   Pilot on 16 existing Champion games showed Pure-CPU Safe-HTO improves 56.2% (9/16)"
echo "   by -3.75 pcs/game (186.12 -> 182.38, 100% PIMC + SRS verified) — 3.3x bigger gain than on Polaris!"
echo "   Collecting ${N_GAMES} fresh on-policy 8-ply Champion games (seeds 200017..=$((200016+N_GAMES)))"
echo "   -> data/champ_selfplay_b03.json (then Pure-CPU Safe-HTO on local devbox!)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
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

mkdir -p data
OUT_JSON=data/champ_selfplay_b03.json
echo "--- [1/2] Collecting ${N_GAMES} fresh 8-ply Champion games (200017..=$((200016+N_GAMES))) -> $OUT_JSON ---"
DUMP_COMPACT_JSON="$OUT_JSON" \
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet "$N_GAMES" 200017

ls -lh "$OUT_JSON"

echo "--- [2/2] Persisting $OUT_JSON to git ---"
git add -f "$OUT_JSON"
if ! git diff --cached --quiet; then
  git commit -m "data(selfplay): persist ${N_GAMES} fresh 8-ply Champion games (200017..=$((200016+N_GAMES))) from Run #89 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $OUT_JSON" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #89-GPU COMPLETE ==="
