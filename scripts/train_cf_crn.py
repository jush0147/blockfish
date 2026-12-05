#!/usr/bin/env python3
"""
Joint Polaris Imitation + Precision-Weighted True CRN Counterfactual Cost (BFCF0001) trainer.

Trains Champion ResNet (C=48 B=4, unified temp=0.35) on true CRN legal full-rollout
completion cost gaps `dC_true = E_CRN[C(a_1) - C(a_0)]` with inverse-variance precision
weighting `w_i = 1 / (SE_i^2 + sigma0^2)` and Bayesian uncertainty-aware ranking targets:
  1. Precision-weighted shift-invariant SmoothL1 on `(V(a_1) - V(a_0))` vs `clamp(dC_true, -6, 6)`
  2. Uncertainty-calibrated Bradley-Terry soft ranking loss:
       p_target = sigmoid(dC_true / sqrt(SE_i^2 + sigma0^2))
       BCEWithLogits((V(a_1) - V(a_0)) / temp, p_target)
  3. Anchored by Polaris195 + m5005 BFDS0001 (`--max-neg 0`) to prevent catastrophic drift;
     validation stays strictly on held-out Polaris BFDS0001 val games.
"""
import argparse
import os
import struct
import sys
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_resnet import (
    BlockfishResNet,
    GPUUnpacker,
    MOVE_BYTES,
    compute_batched_loss,
    evaluate,
    load_bfds0001,
    pack_batch_indices,
)

CF_REC_BYTES = 56  # 44-byte MoveRec + f32 c_mean + f32 dc_se + f32 v_search
CF_HDR_BYTES = 8   # <IHBB


def load_bfcf0001_files(paths: List[str], sigma0: float = 1.0):
    t0 = time.time()
    raw0_list, raw1_list = [], []
    dc_list, se_list, dv_list, bucket_list = [], [], [], []
    for path in paths:
        with open(path, "rb") as f:
            buf = f.read()
        if buf[:8] != b"BFCF0001":
            raise ValueError(f"Bad magic in {path}: {buf[:8]!r}")
        n_decs, m_worlds, _res = struct.unpack_from("<IHH", buf, 8)
        pos = 16
        for _ in range(n_decs):
            _seed, _step, n_cands, bflag = struct.unpack_from("<IHBB", buf, pos)
            pos += CF_HDR_BYTES
            cands = []
            for _k in range(n_cands):
                raw44 = np.frombuffer(buf, dtype=np.uint8, count=MOVE_BYTES, offset=pos).copy()
                c_mean, dc_se, v_s = struct.unpack_from("<fff", buf, pos + MOVE_BYTES)
                pos += CF_REC_BYTES
                cands.append((raw44, c_mean, dc_se, v_s))
            r0, c0, _se0, v0 = cands[0]
            for r1, c1, se1, v1 in cands[1:]:
                if not (np.isfinite(c0) and np.isfinite(c1) and np.isfinite(se1)):
                    continue
                raw0_list.append(r0)
                raw1_list.append(r1)
                dc_list.append(c1 - c0)
                se_list.append(max(float(se1), 0.25))
                dv_list.append(v1 - v0)
                bucket_list.append(bflag)

    if not dc_list:
        raise RuntimeError("No valid BFCF0001 pairs loaded!")
    raw0 = np.stack(raw0_list, axis=0)
    raw1 = np.stack(raw1_list, axis=0)
    dc = np.array(dc_list, dtype=np.float32)
    se = np.array(se_list, dtype=np.float32)
    dv = np.array(dv_list, dtype=np.float32)
    w = 1.0 / (se * se + sigma0 * sigma0)
    w = (w / w.mean()).astype(np.float32)
    n_flips = int((dc < 0).sum())
    n_sig_flips = int((dc < -1.5 * se).sum())
    print(
        f"Loaded BFCF0001 ({len(paths)} files): n_pairs={len(dc)}, "
        f"mean_dC={dc.mean():+.2f}, mean_SE={se.mean():.2f}, "
        f"flips(dC<0)={n_flips} (sig={n_sig_flips}) in {time.time()-t0:.2f}s",
        flush=True,
    )
    return {
        "raw0": raw0,
        "raw1": raw1,
        "dc": dc,
        "se": se,
        "dv": dv,
        "w": w,
        "n_pairs": len(dc),
    }


def compute_cf_crn_loss(
    v0: torch.Tensor,
    v1: torch.Tensor,
    dc_true: torch.Tensor,
    dc_se: torch.Tensor,
    weights: torch.Tensor,
    temp: float = 0.35,
    sigma0: float = 1.0,
    max_margin: float = 6.0,
):
    dv_pred = v1 - v0
    # 1. Precision-weighted shift-invariant SmoothL1 on clamped dC_true
    dc_clip = dc_true.clamp(-max_margin, max_margin)
    reg_per = F.smooth_l1_loss(dv_pred, dc_clip, beta=1.0, reduction="none")
    reg_loss = (weights * reg_per).mean()

    # 2. Uncertainty-aware soft Bradley-Terry ranking loss:
    #    p_target = sigmoid(dC_true / sqrt(SE^2 + sigma0^2))
    denom = torch.sqrt(dc_se * dc_se + sigma0 * sigma0)
    p_target = torch.sigmoid(dc_true / denom)
    rank_per = F.binary_cross_entropy_with_logits(dv_pred / temp, p_target, reduction="none")
    rank_loss = (weights * rank_per).mean()

    return 0.5 * rank_loss + 0.5 * reg_loss, rank_loss.detach(), reg_loss.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="BFDS0001 Polaris/m5005 anchor dataset")
    ap.add_argument("--cf", nargs="+", required=True, help="One or more BFCF0001 CRN counterfactual files")
    ap.add_argument("--init-ckpt", required=True, help="Starting Champion checkpoint")
    ap.add_argument("--out", required=True, help="Output checkpoint path")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--cf-batch-size", type=int, default=32)
    ap.add_argument("--max-neg", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--val-weight", type=float, default=0.05)
    ap.add_argument("--cf-weight", type=float, default=0.35)
    ap.add_argument("--sigma0", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {device} | amp_dtype={amp_dtype}", flush=True)

    ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
    temp = float(ckpt.get("temp", 0.35))
    model = BlockfishResNet(
        in_ch=ckpt.get("in_ch", 8),
        g_dim=ckpt.get("g_dim", 61),
        channels=ckpt["channels"],
        blocks=ckpt["blocks"],
        unified=ckpt.get("unified", True),
        temp=temp,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    unpacker = GPUUnpacker(order_blind=False).to(device)

    data = load_bfds0001(args.data)
    all_idx = np.arange(len(data["targets"]))
    train_idx = all_idx[~data["is_val"]]
    val_idx = all_idx[data["is_val"]]
    cf_data = load_bfcf0001_files(args.cf, sigma0=args.sigma0)
    cf_all = np.arange(cf_data["n_pairs"])

    val_ce0, val_vmae0, val_top10, val_top30 = evaluate(model, unpacker, data, val_idx, 256, device, amp_dtype)
    print(
        f"INIT ({args.init_ckpt}): val_ce={val_ce0:.4f} val_top1={val_top10:.2f}% "
        f"val_top3={val_top30:.2f}% val_vmae={val_vmae0:.2f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    rng = np.random.default_rng(args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best_score = float("inf")

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(train_idx)
        cf_perm = rng.permutation(cf_all)
        cf_ptr = 0

        tr_ce, tr_rk, tr_rg, steps = 0.0, 0.0, 0.0, 0

        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            raw_cat, dec_id, pos_in_dec, star_flat, targets_np, rem_np, B, M_max = pack_batch_indices(
                data, idx, max_neg=args.max_neg, rng=rng
            )
            bs_cf = min(args.cf_batch_size, len(cf_all))
            if cf_ptr + bs_cf > len(cf_perm):
                cf_perm = rng.permutation(cf_all)
                cf_ptr = 0
            c_idx = cf_perm[cf_ptr : cf_ptr + bs_cf]
            cf_ptr += bs_cf

            cf_raw = np.concatenate([cf_data["raw0"][c_idx], cf_data["raw1"][c_idx]], axis=0)
            raw_t = torch.from_numpy(raw_cat).to(device, non_blocking=True)
            dec_id_t = torch.from_numpy(dec_id).to(device, non_blocking=True)
            pos_t = torch.from_numpy(pos_in_dec).to(device, non_blocking=True)
            star_t = torch.from_numpy(star_flat).to(device, non_blocking=True)
            targets_t = torch.from_numpy(targets_np).to(device, non_blocking=True)
            rem_t = torch.from_numpy(rem_np).to(device, non_blocking=True)

            cf_raw_t = torch.from_numpy(cf_raw).to(device, non_blocking=True)
            dc_t = torch.from_numpy(cf_data["dc"][c_idx]).to(device, non_blocking=True)
            se_t = torch.from_numpy(cf_data["se"][c_idx]).to(device, non_blocking=True)
            w_t = torch.from_numpy(cf_data["w"][c_idx]).to(device, non_blocking=True)

            boards, gvec = unpacker(raw_t)
            cf_boards, cf_gvec = unpacker(cf_raw_t)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, vals = model(boards, gvec)
                loss_im, ce, _vmae, _c1, _ = compute_batched_loss(
                    logits.float(), vals.float(), dec_id_t, pos_t, star_t, targets_t, rem_t, B, M_max, args.val_weight
                )
                _, cf_vals = model(cf_boards, cf_gvec)
                cf_vals_f = cf_vals.float()
                v0, v1 = cf_vals_f[:bs_cf], cf_vals_f[bs_cf:]
                loss_cf, rk_d, rg_d = compute_cf_crn_loss(
                    v0, v1, dc_t, se_t, w_t, temp=temp, sigma0=args.sigma0
                )
                loss = loss_im + args.cf_weight * loss_cf

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            tr_ce += ce.item()
            tr_rk += rk_d.item()
            tr_rg += rg_d.item()
            steps += 1

        sched.step()
        val_ce, val_vmae, val_top1, val_top3 = evaluate(model, unpacker, data, val_idx, 256, device, amp_dtype)
        joint_sc = val_ce + args.val_weight * val_vmae
        marker = ""
        if joint_sc < best_score:
            best_score = joint_sc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "channels": ckpt["channels"],
                    "blocks": ckpt["blocks"],
                    "in_ch": ckpt.get("in_ch", 8),
                    "g_dim": ckpt.get("g_dim", 61),
                    "unified": ckpt.get("unified", True),
                    "temp": temp,
                    "val_ce": val_ce,
                    "val_top1": val_top1,
                    "val_top3": val_top3,
                    "val_vmae": val_vmae,
                    "epoch": ep,
                },
                args.out,
            )
            marker = " *BEST*"
        print(
            f"ep {ep:2d}/{args.epochs} | lr={opt.param_groups[0]['lr']:.5f} | "
            f"tr_ce={tr_ce/steps:.4f} cf_rk={tr_rk/steps:.4f} cf_rg={tr_rg/steps:.4f} | "
            f"val_ce={val_ce:.4f} val_top1={val_top1:.2f}% val_top3={val_top3:.2f}% val_vmae={val_vmae:.2f} | "
            f"{time.time()-t0:.1f}s{marker}",
            flush=True,
        )

    print(f"DONE! Saved CRN counterfactual checkpoint to {args.out}", flush=True)


if __name__ == "__main__":
    main()
