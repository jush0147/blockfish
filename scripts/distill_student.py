#!/usr/bin/env python3
"""Knowledge Distillation trainer: distill Champion BlockfishResNet (C=48 B=4) into a fast Student (C=32 B=3).

Supervises ALL ~45 legal moves per decision with:
  L = KL(student_policy || teacher_policy) + val_weight * SmoothL1(student_V, teacher_V, beta=0.25)
"""
import argparse
import os
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_resnet import (
    load_bfds0001,
    GPUUnpacker,
    BlockfishResNet,
    pack_batch_indices,
)


@torch.no_grad()
def evaluate_distill(teacher, student, unpacker, data, val_idx, batch_size, device, amp_dtype):
    student.eval()
    use_amp = device.type == "cuda"
    tot_ce = 0.0
    tot_kl = 0.0
    tot_vmae = 0.0
    tot_moves = 0
    tot_t_top1 = 0
    tot_t_top3 = 0
    tot_n = 0

    for i in range(0, len(val_idx), batch_size):
        bidx = val_idx[i : i + batch_size]
        raw_np, dec_id_np, pos_np, _star_np, targets_np, _rem_np, B, M_max = pack_batch_indices(
            data, bidx, max_neg=0
        )
        raw_t = torch.from_numpy(raw_np).to(device, non_blocking=True)
        dec_id_t = torch.from_numpy(dec_id_np).to(device, non_blocking=True)
        pos_t = torch.from_numpy(pos_np).to(device, non_blocking=True)
        targets_t = torch.from_numpy(targets_np).to(device, non_blocking=True)

        boards, gvec = unpacker(raw_t)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            t_logits, t_vals = teacher(boards, gvec)
            s_logits, s_vals = student(boards, gvec)
        t_logits, t_vals = t_logits.float(), t_vals.float()
        s_logits, s_vals = s_logits.float(), s_vals.float()

        pad_t = t_logits.new_full((B, M_max), -1e9)
        pad_s = s_logits.new_full((B, M_max), -1e9)
        pad_t[dec_id_t, pos_t] = t_logits
        pad_s[dec_id_t, pos_t] = s_logits

        ce = F.cross_entropy(pad_s, targets_t).item()
        p_t = F.softmax(pad_t, dim=1)
        log_p_s = F.log_softmax(pad_s, dim=1)
        kl = F.kl_div(log_p_s, p_t, reduction="batchmean").item()

        tot_ce += ce * B
        tot_kl += kl * B
        tot_vmae += (s_vals - t_vals).abs().sum().item()
        tot_moves += int(s_vals.numel())

        t_arg = pad_t.argmax(dim=1)
        s_arg = pad_s.argmax(dim=1)
        tot_t_top1 += int((s_arg == t_arg).sum().item())

        k3 = min(3, M_max)
        t_k3 = pad_t.topk(k=k3, dim=1).indices.cpu().numpy()
        s_k3 = pad_s.topk(k=k3, dim=1).indices.cpu().numpy()
        for b in range(B):
            if set(t_k3[b].tolist()) == set(s_k3[b].tolist()):
                tot_t_top3 += 1
        tot_n += B

    n = max(tot_n, 1)
    return (
        tot_ce / n,
        tot_kl / n,
        tot_vmae / max(tot_moves, 1),
        100.0 * tot_t_top1 / n,
        100.0 * tot_t_top3 / n,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val-weight", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-decs", type=int, default=0, help="Optional cap for fast smoke tests (0=all)")
    ap.add_argument("--max-val-decs", type=int, default=0, help="Optional cap on val decisions for fast smoke tests (0=all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--git-push-best", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda"
    print(f"Device: {device} | amp_dtype={amp_dtype}", flush=True)

    t_ck = torch.load(args.teacher, map_location=device, weights_only=False)
    teacher = BlockfishResNet(
        in_ch=t_ck.get("in_ch", 8),
        g_dim=t_ck.get("g_dim", 61),
        channels=t_ck["channels"],
        blocks=t_ck["blocks"],
        unified=t_ck.get("unified", True),
        temp=t_ck.get("temp", 0.35),
    ).to(device)
    teacher.load_state_dict(t_ck["state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = BlockfishResNet(
        in_ch=t_ck.get("in_ch", 8),
        g_dim=t_ck.get("g_dim", 61),
        channels=args.channels,
        blocks=args.blocks,
        unified=t_ck.get("unified", True),
        temp=t_ck.get("temp", 0.35),
    ).to(device)
    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = sum(p.numel() for p in student.parameters())
    print(
        f"Teacher: C={t_ck['channels']} B={t_ck['blocks']} ({t_params:,} params, val_ce={t_ck.get('val_ce', -1):.4f}) "
        f"-> Student: C={args.channels} B={args.blocks} ({s_params:,} params, {t_params/s_params:.2f}x smaller)",
        flush=True,
    )

    data = load_bfds0001(args.data)
    train_idx = np.where(~data["is_val"])[0]
    val_idx = np.where(data["is_val"])[0]
    if args.max_train_decs > 0:
        train_idx = train_idx[: args.max_train_decs]
    if args.max_val_decs > 0:
        val_idx = val_idx[: args.max_val_decs]
    unpacker = GPUUnpacker(order_blind=False).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = 1e9
    rng = np.random.default_rng(args.seed)

    def push_best(ep_num, vce, tkl, vmae, t1):
        if not args.git_push_best:
            return
        try:
            subprocess.run(["git", "add", "-f", args.out], check=True)
            if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode != 0:
                subprocess.run(
                    [
                        "git",
                        "commit",
                        "-m",
                        f"ckpt(distill): {os.path.basename(args.out)} ep={ep_num} t_kl={tkl:.4f} vmae={vmae:.3f} t_top1={t1:.1f}% [skip ci]",
                    ],
                    check=True,
                )
                subprocess.run(["git", "pull", "--rebase"], check=True)
                subprocess.run(["git", "push"], check=True)
                print(f"  [AUTO_PUSH_OK] {args.out} (ep={ep_num})", flush=True)
        except Exception as e:
            print(f"  [AUTO_PUSH_WARN] {e}", flush=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        student.train()
        perm = rng.permutation(train_idx)
        tr_kl = 0.0
        tr_vmae = 0.0
        tr_n = 0
        total_batches = (len(perm) + args.batch_size - 1) // args.batch_size

        for bi, i in enumerate(range(0, len(perm), args.batch_size), start=1):
            bidx = perm[i : i + args.batch_size]
            raw_np, dec_id_np, pos_np, _star_np, _targets_np, _rem_np, B, M_max = pack_batch_indices(
                data, bidx, max_neg=0
            )
            raw_t = torch.from_numpy(raw_np).to(device, non_blocking=True)
            dec_id_t = torch.from_numpy(dec_id_np).to(device, non_blocking=True)
            pos_t = torch.from_numpy(pos_np).to(device, non_blocking=True)

            boards, gvec = unpacker(raw_t)
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                t_logits, t_vals = teacher(boards, gvec)
            t_logits = t_logits.float()
            t_vals = t_vals.float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                s_logits, s_vals = student(boards, gvec)
                s_logits_f = s_logits.float()
                s_vals_f = s_vals.float()
                pad_t = t_logits.new_full((B, M_max), -1e9)
                pad_s = s_logits_f.new_full((B, M_max), -1e9)
                pad_t[dec_id_t, pos_t] = t_logits
                pad_s[dec_id_t, pos_t] = s_logits_f
                p_t = F.softmax(pad_t, dim=1)
                log_p_s = F.log_softmax(pad_s, dim=1)
                kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean")
                v_loss = F.smooth_l1_loss(s_vals_f, t_vals, beta=0.25)
                loss = kl_loss + args.val_weight * v_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            tr_kl += kl_loss.item() * B
            tr_vmae += (s_vals_f.detach() - t_vals).abs().mean().item() * B
            tr_n += B
            if ep == 1 and bi % 250 == 0:
                print(
                    f"  [ep 1 | batch {bi}/{total_batches} | {time.time()-t0:.1f}s | tr_kl={tr_kl/tr_n:.4f} tr_vmae={tr_vmae/tr_n:.4f}]",
                    flush=True,
                )

        sched.step()
        val_ce, val_kl, val_vmae, t_top1, t_top3 = evaluate_distill(
            teacher, student, unpacker, data, val_idx, args.batch_size * 2, device, amp_dtype
        )
        score = val_kl + args.val_weight * val_vmae
        dt = time.time() - t0
        marker = ""
        if score < best_score:
            best_score = score
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save(
                {
                    "state_dict": student.state_dict(),
                    "channels": args.channels,
                    "blocks": args.blocks,
                    "in_ch": t_ck.get("in_ch", 8),
                    "g_dim": t_ck.get("g_dim", 61),
                    "unified": t_ck.get("unified", True),
                    "temp": t_ck.get("temp", 0.35),
                    "val_ce": val_ce,
                    "val_t_kl": val_kl,
                    "val_t_vmae": val_vmae,
                    "val_t_top1": t_top1,
                    "val_t_top3": t_top3,
                    "epoch": ep,
                    "distilled_from": os.path.basename(args.teacher),
                },
                args.out,
            )
            marker = " *BEST*"
        print(
            f"ep {ep:2d}/{args.epochs} | lr={sched.get_last_lr()[0]:.5f} | "
            f"tr_kl={tr_kl/max(tr_n,1):.4f} tr_vmae={tr_vmae/max(tr_n,1):.4f} | "
            f"val_ce={val_ce:.4f} t_kl={val_kl:.4f} t_vmae={val_vmae:.4f} "
            f"t_top1={t_top1:5.2f}% t_top3={t_top3:5.2f}% | {dt:.1f}s{marker}",
            flush=True,
        )
        if marker:
            push_best(ep, val_ce, val_kl, val_vmae, t_top1)

    print(f"DONE! Best distill score={best_score:.4f} saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
