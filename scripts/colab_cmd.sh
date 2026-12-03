#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
echo "================================================================"
echo " Colab Run #77-GPU (8-PLY BEAM.RS PAIRED A/B: 3-MODEL ENSEMBLE vs CHAMPION)"
echo "   Ensemble (equal average of 3 diverse C=48 B=4 unified ResNets):"
echo "     1. polaris195_m5005_resnet_c48b4_u.pt (Champion, rep=2, s42,  val_ce=0.8103)"
echo "     2. polaris195_m5005_s202_c48b4_u.pt   (Model B,  rep=2, s202, val_ce=0.7875)"
echo "     3. polaris195_rep4_s303_c48b4_u.pt    (Model C,  rep=4, s303, val_ce=0.8102, top1=75.40%)"
echo "   Locked search: fullmlp_2stage_w16_resnet (H=8, W=16, B=28, k=56, BC-4 pre, a=80%, cvar=+25)"
echo "   Champion paired baselines:"
echo "     101..=105    (n=5): 180.80 [175, 182, 182, 183, 182]"
echo "     30001..=30005(n=5): 184.60 [183, 184, 180, 188, 188]"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================================================================"

echo "--- [0/2] Building bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example bench_legal

M1=models/polaris195_m5005_resnet_c48b4_u.pt
M2=models/polaris195_m5005_s202_c48b4_u.pt
M3=models/polaris195_rep4_s303_c48b4_u.pt
ls -lh "$M1" "$M2" "$M3"

SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "${M1},${M2},${M3}" --sock "$SOCK" --max-chunk 16384 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 1 40); do
  [ -S "$SOCK" ] && break
  sleep 0.5
done

echo "--- [1/2] 3-Model Ensemble in 8-ply beam.rs on 101..=105 (n=5) vs Champion 180.80 ---"
RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 101

if [ "$NCORES" -ge 6 ]; then
  echo "--- [2/2] 3-Model Ensemble in 8-ply beam.rs on 30001..=30005 (n=5) vs Champion 184.60 ---"
  RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 \
    ./target/release/examples/bench_legal \
    wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 5 30001
else
  echo "--- [2/2] Skipping 30001..=30005 on ${NCORES}-core VM to stay safely under timeout ---"
fi

kill $SRV_PID 2>/dev/null || true
wait $SRV_PID 2>/dev/null || true
echo "=== Colab Run #77-GPU COMPLETE ==="
