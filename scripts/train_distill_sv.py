#!/usr/bin/env python3
"""
Joint Polaris Imitation + 8-Ply PIMC Search-Value Distillation (BFSV0001) trainer.

Uses shift-invariant relative distillation on BFSV0001 so CVaR/horizon offsets in
`last_pimc_reranked()` never corrupt the absolute piece-count scale of V(s'):
  1. Soft-KL distillation: KL(softmax(-v_search / tau_s) || softmax(-V_pred / temp))
  2. Clipped relative margin Huber loss:
       SmoothL1((V_pred(a_k) - V_pred(a_0)) - clamp(v_search(a_k) - v_search(a_0), 0, max_margin))
  3. Strict outlier filtering: drops decisions with rem_g <= 12 or search span > 15.0 pcs
     to exclude partial-world terminal win / topout contamination.
  4. All BFSV0001 data is 100% training-only; validation stays strictly on held-out
     Polaris BFDS0001 val games (zero train/val leakage).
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

SV_REC_BYTES = 48  # 44-byte MoveRec + f32 v_search
SV_HDR_BYTES = 12  # <IHHBBH


def load_bfsv0001_files(paths: List[str], min_rem_g: int = 13, max_span: float = 15.0):
    t0 = time.time()
    all_raw = []
    all_v = []
    offsets = [0]
    total_cands = 0
    kept_decs = 0
    dropped_decs = 0

    for path in paths:
        with open(path, "rb") as f:
            buf = f.read()
        if buf[:8] != b"BFSV0001":
            raise ValueError(f"Bad magic in {path}: {buf[:8]!r}")
        _n_games, n_decs = struct.unpack_from("<II", buf, 8)
        pos = 16
        for _ in range(n_decs):
            _seed, _step, _rem_pcs, n_cands, _flags, _res = struct.unpack_from("<IHHBBH", buf, pos)
            pos += SV_HDR_BYTES
            nbytes = n_cands * SV_REC_BYTES
            chunk = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=pos).reshape(n_cands, SV_REC_BYTES)
            pos += nbytes

            raw44 = chunk[:, :MOVE_BYTES]
            v_sc = np.frombuffer(chunk[:, MOVE_BYTES:].tobytes(), dtype=np.float32)
            rem_g_min = int(raw44[:, 34].min())
            rows_max = int(raw44[:, 32].max()) if n_cands > 0 else 99
            span = float(v_sc.max() - v_sc.min()) if n_cands > 0 else 999.0
            if n_cands < 2 or rem_g_min < min_rem_g or rows_max > 16 or span > max_span or not np.isfinite(v_sc).all():
                dropped_decs += 1
                continue
            all_raw.append(raw44.copy())
            all_v.append(v_sc.copy())
            total_cands += n_cands
            offsets.append(total_cands)
            kept_decs += 1

    if kept_decs == 0:
        raise RuntimeError("No valid BFSV0001 decisions after filtering!")

    moves_raw = np.concatenate(all_raw, axis=0)
    v_search = np.concatenate(all_v, axis=0)
    offsets_arr = np.array(offsets, dtype=np.int64)
    print(
        f"Loaded BFSV0001 ({len(paths)} files): kept={kept_decs:,} decs ({total_cands:,} cands), "
        f"dropped={dropped_decs:,} outliers in {time.time()-t0:.2f}s",
        flush=True,
    )
    return {"moves_raw": moves_raw, "v_search": v_search, "offsets": offsets_arr, "n_decs": kept_decs}


def pack_sv_batch(sv_data, dec_indices: np.ndarray):
    offsets = sv_data["offsets"]
    moves_raw = sv_data["moves_raw"]
    v_search = sv_data["v_search"]
    counts = (offsets[dec_indices + 1] - offsets[dec_indices]).astype(np.int64)
    B = len(dec_indices)
    M_max = int(counts.max())
    total_m = int(counts.sum())

    raw_cat = np.empty((total_m, MOVE_BYTES), dtype=np.uint8)
    v_cat = np.empty(total_m, dtype=np.float32)
    dec_id = np.empty(total_m, dtype=np.int64)
    pos_in_dec = np.empty(total_m, dtype=np.int64)
    best_flat = np.empty(B, dtype=np.int64)

    cur = 0
    for b in range(B):
        di = int(dec_indices[b])
        s = int(offsets[di])
        e = int(offsets[di + 1])
        c = e - s
        raw_cat[cur : cur + c] = moves_raw[s:e]
        v_cat[cur : cur + c] = v_search[s:e]
        dec_id[cur : cur + c] = b
        pos_in_dec[cur : cur + c] = np.arange(c, dtype=np.int64)
        # last_pimc_reranked is sorted ascending, but use argmin explicitly for safety
        best_flat[b] = cur + int(np.argmin(v_search[s:e]))
        cur += c

    return raw_cat, v_cat, dec_id, pos_in_dec, best_flat, B, M_max


def compute_sv_distill_loss(
    logits: torch.Tensor,
    vals: torch.Tensor,
    v_search: torch.Tensor,
    dec_id: torch.Tensor,
    pos_in_dec: torch.Tensor,
    best_flat: torch.Tensor,
    B: int,
    M_max: int,
    tau_s: float = 0.50,
    max_margin: float = 6.0,
    margin_w: float = 0.30,
):
    # 1. Shift-invariant Soft-KL over padded (B, M_max) candidate grid
    pad_logits = torch.full((B, M_max), -1e9, device=logits.device, dtype=logits.dtype)
    pad_logits[dec_id, pos_in_dec] = logits

    pad_tlogits = torch.full((B, M_max), -1e9, device=logits.device, dtype=logits.dtype)
    pad_tlogits[dec_id, pos_in_dec] = -v_search / tau_s

    log_p = F.log_softmax(pad_logits, dim=1)
    target_p = F.softmax(pad_tlogits, dim=1)
    # KL(target_p || p) = sum target_p * (log target_p - log_p)
    kl = F.kl_div(log_p, target_p, reduction="batchmean")

    # 2. Shift-invariant clipped relative margin loss: (V(a_k) - V(a_0)) vs (v_s(a_k) - v_s(a_0))
    v0_pred = vals[best_flat][dec_id]
    v0_targ = v_search[best_flat][dec_id]
    pred_diff = vals - v0_pred
    targ_diff = (v_search - v0_targ).clamp(0.0, max_margin)
    margin_loss = F.smooth_l1_loss(pred_diff, targ_diff, beta=0.5)

    return kl + margin_w * margin_loss, kl.detach(), margin_loss.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="BFDS0001 Polaris/mix dataset")
    ap.add_argument("--sv", nargs="+", required=True, help="One or more BFSV0001 search-value files")
    ap.add_argument("--init-ckpt", required=True, help="Starting Champion checkpoint to fine-tune")
    ap.add_argument("--out", required=True, help="Output checkpoint path")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--sv-batch-size", type=int, default=64)
    ap.add_argument("--max-neg", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--val-weight", type=float, default=0.05)
    ap.add_argument("--sv-weight", type=float, default=0.50)
    ap.add_argument("--tau-s", type=float, default=0.50)
    ap.add_argument("--margin-w", type=float, default=0.30)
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
    model = BlockfishResNet(
        in_ch=ckpt.get("in_ch", 8),
        g_dim=ckpt.get("g_dim", 61),
        channels=ckpt["channels"],
        blocks=ckpt["blocks"],
        unified=ckpt.get("unified", True),
        temp=ckpt.get("temp", 0.35),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    unpacker = GPUUnpacker(order_blind=False).to(device)

    data = load_bfds0001(args.data)
    all_idx = np.arange(len(data["targets"]))
    train_idx = all_idx[~data["is_val"]]
    val_idx = all_idx[data["is_val"]]
    sv_data = load_bfsv0001_files(args.sv)
    sv_all = np.arange(sv_data["n_decs"])

    val_ce0, val_vmae0, val_top10, val_top30 = evaluate(model, unpacker, data, val_idx, 256, device, amp_dtype)
    print(
        f"INIT ({args.init_ckpt}): val_ce={val_ce0:.4f} val_top1={val_top10:.2f}% "
        f"val_top3={val_top30:.2f}% val_vmae={val_vmae0:.2f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    rng = np.random.default_rng(args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best_score = float("inf")

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(train_idx)
        sv_perm = rng.permutation(sv_all)
        sv_ptr = 0

        tr_ce = 0.0
        tr_kl = 0.0
        tr_mg = 0.0
        steps = 0

        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            raw_cat, dec_id, pos_in_dec, star_flat, targets_np, rem_np, B, M_max = pack_batch_indices(
                data, idx, max_neg=args.max_neg, rng=rng
            )
            if sv_ptr + args.sv_batch_size > len(sv_perm):
                sv_perm = rng.permutation(sv_all)
                sv_ptr = 0
            sv_idx = sv_perm[sv_ptr : sv_ptr + args.sv_batch_size]
            sv_ptr += args.sv_batch_size
            sv_raw, sv_v, sv_did, sv_pos, sv_best, sv_B, sv_M = pack_sv_batch(sv_data, sv_idx)

            raw_t = torch.from_numpy(raw_cat).to(device, non_blocking=True)
            dec_id_t = torch.from_numpy(dec_id).to(device, non_blocking=True)
            pos_t = torch.from_numpy(pos_in_dec).to(device, non_blocking=True)
            star_t = torch.from_numpy(star_flat).to(device, non_blocking=True)
            targets_t = torch.from_numpy(targets_np).to(device, non_blocking=True)
            rem_t = torch.from_numpy(rem_np).to(device, non_blocking=True)

            sv_raw_t = torch.from_numpy(sv_raw).to(device, non_blocking=True)
            sv_v_t = torch.from_numpy(sv_v).to(device, non_blocking=True)
            sv_did_t = torch.from_numpy(sv_did).to(device, non_blocking=True)
            sv_pos_t = torch.from_numpy(sv_pos).to(device, non_blocking=True)
            sv_best_t = torch.from_numpy(sv_best).to(device, non_blocking=True)

            boards, gvec = unpacker(raw_t)
            sv_boards, sv_gvec = unpacker(sv_raw_t)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, vals = model(boards, gvec)
                loss_im, ce, _vmae, _c1, _ = compute_batched_loss(
                    logits.float(), vals.float(), dec_id_t, pos_t, star_t, targets_t, rem_t, B, M_max, args.val_weight
                )
                sv_logits, sv_vals = model(sv_boards, sv_gvec)
                loss_sv, kl_d, mg_d = compute_sv_distill_loss(
                    sv_logits.float(),
                    sv_vals.float(),
                    sv_v_t,
                    sv_did_t,
                    sv_pos_t,
                    sv_best_t,
                    sv_B,
                    sv_M,
                    tau_s=args.tau_s,
                    margin_w=args.margin_w,
                )
                loss = loss_im + args.sv_weight * loss_sv

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            tr_ce += ce.item()
            tr_kl += kl_d.item()
            tr_mg += mg_d.item()
            steps += 1

        sched.step()
        val_ce, val_vmae, val_top1, val_top3 = evaluate(model, unpacker, data, val_idx, 256, device, amp_dtype)
        # Joint selection score combining val_ce + val_weight * val_vmae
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
                    "temp": ckpt.get("temp", 0.35),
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
            f"tr_ce={tr_ce/steps:.4f} sv_kl={tr_kl/steps:.4f} sv_mg={tr_mg/steps:.4f} | "
            f"val_ce={val_ce:.4f} val_top1={val_top1:.2f}% val_top3={val_top3:.2f}% val_vmae={val_vmae:.2f} | "
            f"{time.time()-t0:.1f}s{marker}",
            flush=True,
        )

    print(f"DONE! Saved distilled checkpoint to {args.out}", flush=True)


if __name__ == "__main__":
    main()
