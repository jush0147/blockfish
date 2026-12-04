#!/usr/bin/env python3
"""Quick 15s diagnostic comparing V(s') scale, spread, and cross-state calibration across checkpoints."""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_resnet import load_bfds0001, GPUUnpacker, BlockfishResNet


@torch.no_grad()
def eval_ckpt(ckpt_path: str, data: dict, val_idx: np.ndarray, unpacker: GPUUnpacker, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BlockfishResNet(
        in_ch=ck.get("in_ch", 8),
        g_dim=ck.get("g_dim", 61),
        channels=ck["channels"],
        blocks=ck["blocks"],
        unified=ck.get("unified", True),
        temp=ck.get("temp", 0.35),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    offsets = data["offsets"]
    moves_raw = data["moves_raw"]
    targets = data["targets"]
    rem_pcs = data["rem_pcs"]

    within_stds = []
    chosen_resids = []
    target_resids = []
    v_errs = []
    all_v_resids = []

    for i in range(0, len(val_idx), 128):
        batch_idx = val_idx[i : i + 128]
        counts = (offsets[batch_idx + 1] - offsets[batch_idx]).astype(np.int64)
        chunks = [moves_raw[offsets[j] : offsets[j + 1]] for j in batch_idx]
        flat_raw = np.concatenate(chunks, axis=0)
        raw_t = torch.from_numpy(flat_raw).to(device, non_blocking=True)
        boards, gvec = unpacker(raw_t)
        _, vals = model(boards, gvec)
        vals_np = vals.float().cpu().numpy()
        rem_g_np = (gvec[:, 55].float().cpu().numpy()) * 100.0
        resids_np = vals_np - 1.65 * rem_g_np

        pos = 0
        for bi, c in enumerate(counts):
            di = batch_idx[bi]
            v_slice = vals_np[pos : pos + c]
            r_slice = resids_np[pos : pos + c]
            t = int(targets[di])
            within_stds.append(float(np.std(v_slice)))
            chosen_resids.append(float(r_slice[int(np.argmin(v_slice))]))
            target_resids.append(float(r_slice[t]))
            v_errs.append(float(v_slice[t] - rem_pcs[di]))
            all_v_resids.append(r_slice)
            pos += c

    all_r = np.concatenate(all_v_resids)
    v_errs_np = np.array(v_errs)
    chosen_r = np.array(chosen_resids)
    target_r = np.array(target_resids)
    print(
        f"{ckpt_path:48s} | val_ce={ck.get('val_ce', -1):.4f} "
        f"| within_std(V)={np.mean(within_stds):.3f} "
        f"| resid_mean={np.mean(all_r):+.2f} resid_std={np.std(all_r):.3f} "
        f"| tgt_resid_std={np.std(target_r):.3f} chosen_resid_mean={np.mean(chosen_r):+.2f} "
        f"| vmae={np.mean(np.abs(v_errs_np)):.3f} vbias={np.mean(v_errs_np):+.3f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-decs", type=int, default=0, help="Optional limit on val decisions (0=all)")
    ap.add_argument("ckpts", nargs="+")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_bfds0001(args.data)
    val_idx = np.where(data["is_val"])[0]
    if args.max_decs > 0:
        val_idx = val_idx[: args.max_decs]
    unpacker = GPUUnpacker(order_blind=False).to(device)
    print(f"=== Value Scale & Calibration Diagnostic (val_decs={len(val_idx)}, device={device}) ===", flush=True)
    for p in args.ckpts:
        eval_ckpt(p, data, val_idx, unpacker, device)


if __name__ == "__main__":
    main()
