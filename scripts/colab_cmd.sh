#!/usr/bin/env bash
set -euo pipefail

NCORES=$(nproc)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")

echo "================================================================"
echo " Colab Run #112-GPU (PRECISION-WEIGHTED CRN COUNTERFACTUAL TRAINING + n=12 EVAL)"
echo "   Init: Champion models/polaris195_m5005_resnet_c48b4_u.pt (C=48 B=4, temp=0.35)"
echo "   Joint Training:"
echo "     - Polaris195 x2 + PolarisExtra71 + m5005_elite (BFDS0001, --max-neg 0)"
echo "     - data/champ_cf_b01.bin (100 high-leverage BC-4 CRN pairs, M=8, 0 topout)"
echo "       Inverse-variance precision-weighted SmoothL1 + Uncertainty-aware BT ranking"
echo "   Out: models/polaris195_cf1_crn_c48b4_u.pt"
echo "   Eval: Paired lossless fp16 --fast 8-ply PIMC on 30001..=30012 (n=12)"
echo "         vs Champion baseline: 183.92 (min=175, <=180: 5/12, <=178: 3/12, 0/12 top)"
echo "   (test20 40001..=40020 STRICTLY SEALED)"
echo "   GPU: ${GPU_NAME} | Cores: ${NCORES} | RAM: $(free -h | awk '/^Mem:/{print $2}')"
echo "================================================================"

echo "--- [0/4] Building export_polaris_bfds & bench_legal ---"
cargo build --release --manifest-path blockfish-engine/Cargo.toml --features block-stacker \
  --example export_polaris_bfds --example bench_legal

echo "--- [1/4] Exporting BFDS0001 Polaris/m5005 anchor ---"
./target/release/examples/export_polaris_bfds bfds_mix3 \
  scripts/polaris195_compact.json \
  scripts/polaris_extra71_compact.json \
  scripts/m5005_elite_compact.json \
  /tmp/mix3_bfds.bin 2
trap 'rm -f /tmp/mix3_bfds.bin /tmp/beam_resnet.sock; [ -n "${SRV_PID:-}" ] && kill $SRV_PID 2>/dev/null || true' EXIT

echo "--- [2/4] Fine-tuning Champion on True CRN Counterfactual Costs (4 ep, cf_w=0.35) ---"
CKPT=models/polaris195_cf1_crn_c48b4_u.pt
python3 scripts/train_cf_crn.py \
  --data /tmp/mix3_bfds.bin \
  --cf data/champ_cf_b01.bin \
  --init-ckpt models/polaris195_m5005_resnet_c48b4_u.pt \
  --out "$CKPT" \
  --epochs 4 --batch-size 128 --cf-batch-size 32 --max-neg 0 \
  --lr 0.00015 --wd 0.001 --val-weight 0.05 --cf-weight 0.35 --sigma0 1.0 --seed 42

ls -lh "$CKPT"
echo "--- [2b/4] Value-scale diagnostic vs Champion ---"
python3 scripts/diag_value_scale.py --data /tmp/mix3_bfds.bin \
  models/polaris195_m5005_resnet_c48b4_u.pt "$CKPT" || true

echo "--- [3/4] Persisting $CKPT to git ---"
git add -f "$CKPT"
if ! git diff --cached --quiet; then
  git commit -m "ckpt(cf1): save precision-weighted CRN counterfactual C=48 B=4 from Run #112 [skip ci]"
  git pull --rebase && git push && echo "GIT_PUSH_OK: $CKPT" || echo "GIT_PUSH_DEFERRED: will retry on worker exit"
fi

echo "--- [4/4] Paired Legal 8-ply PIMC Eval on 30001..=30012 (n=12, fp16 --fast) ---"
SOCK=/tmp/beam_resnet.sock
rm -f "$SOCK"
python3 scripts/resnet_eval_server.py --ckpt "$CKPT" --sock "$SOCK" --max-chunk 16384 --dtype fp16 --fast &
SRV_PID=$!
for _ in $(seq 1 240); do
  [ -S "$SOCK" ] && break
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: resnet_eval_server exited prematurely!"
    exit 1
  fi
  sleep 0.5
done

RESNET_SOCK="$SOCK" RESNET_BLEND_PCT=80 PIMC_CVAR=25 PIMC_H=8 PIMC_B=28 PIMC_K=56 \
  ./target/release/examples/bench_legal \
  wg5_lin_sweep models/spatial_bc4.txt fullmlp_2stage_w16_resnet 12 30001 2>&1

python3 -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect('$SOCK')
s.sendall(struct.pack('<I', 0xFFFFFFFF))
s.close()
" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
echo "=== Colab Run #112-GPU COMPLETE ==="
