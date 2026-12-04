#!/usr/bin/env python3
"""GPU inference micro-benchmark + ranking-agreement audit for BlockfishResNet.

Measures throughput (boards/s) and exact Value + candidate-ranking agreement vs fp32 eager
across precision (fp32/bf16/fp16), Conv+BN folding, channels_last (NHWC), and torch.compile.
"""
import argparse
import copy
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_resnet import load_bfds0001, GPUUnpacker, BlockfishResNet


def fold_conv_bn_inplace(model: nn.Module) -> nn.Module:
    """Fold every Conv2d + BatchNorm2d pair in stem and FiLMResBlocks into a single Conv2d."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    # 1. stem: Sequential(Conv2d, BatchNorm2d, SiLU)
    if isinstance(model.stem[0], nn.Conv2d) and isinstance(model.stem[1], nn.BatchNorm2d):
        fused = fuse_conv_bn_eval(model.stem[0], model.stem[1])
        model.stem = nn.Sequential(fused, model.stem[2])

    # 2. Each FiLMResBlock: conv1+bn1, conv2+bn2
    for blk in model.res_blocks:
        if isinstance(blk.conv1, nn.Conv2d) and isinstance(blk.bn1, nn.BatchNorm2d):
            blk.conv1 = fuse_conv_bn_eval(blk.conv1, blk.bn1)
            blk.bn1 = nn.Identity()
        if isinstance(blk.conv2, nn.Conv2d) and isinstance(blk.bn2, nn.BatchNorm2d):
            blk.conv2 = fuse_conv_bn_eval(blk.conv2, blk.bn2)
            blk.bn2 = nn.Identity()
    return model


@torch.no_grad()
def eval_val_predictions(model, unpacker, data, val_idx, device, amp_dtype, use_amp, channels_last, fixed_bs=0):
    offsets = data["offsets"]
    moves_raw = data["moves_raw"]
    chunks = [moves_raw[offsets[j] : offsets[j + 1]] for j in val_idx]
    flat = np.concatenate(chunks, axis=0)
    n_total = flat.shape[0]
    step = fixed_bs if fixed_bs > 0 else 4096
    all_vals = []
    for s in range(0, n_total, step):
        e = min(s + step, n_total)
        cur = flat[s:e]
        real_n = cur.shape[0]
        if fixed_bs > 0 and real_n < fixed_bs:
            pad = np.zeros((fixed_bs - real_n, cur.shape[1]), dtype=cur.dtype)
            cur = np.concatenate([cur, pad], axis=0)
        raw_t = torch.from_numpy(cur.copy()).to(device, non_blocking=True)
        boards, gvec = unpacker(raw_t)
        if channels_last:
            boards = boards.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            _, vals = model(boards, gvec)
        all_vals.append(vals[:real_n].float().cpu().numpy())
    return np.concatenate(all_vals, axis=0)


def compare_rankings(v_ref: np.ndarray, v_test: np.ndarray, data: dict, val_idx: np.ndarray):
    offsets = data["offsets"]
    diff = np.abs(v_test - v_ref)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    top1_agree = 0
    top3_agree = 0
    pos = 0
    for di in val_idx:
        c = int(offsets[di + 1] - offsets[di])
        r_sl = v_ref[pos : pos + c]
        t_sl = v_test[pos : pos + c]
        pos += c
        if int(np.argmin(r_sl)) == int(np.argmin(t_sl)):
            top1_agree += 1
        k = min(3, c)
        r3 = set(np.argsort(r_sl)[:k].tolist())
        t3 = set(np.argsort(t_sl)[:k].tolist())
        if r3 == t3:
            top3_agree += 1
    n = len(val_idx)
    return max_diff, mean_diff, 100.0 * top1_agree / n, 100.0 * top3_agree / n


@torch.no_grad()
def bench_throughput(model, boards, gvec, device, amp_dtype, use_amp, channels_last, warmup=10, iters=30):
    if channels_last:
        boards = boards.to(memory_format=torch.channels_last)
    else:
        boards = boards.contiguous()
    for _ in range(warmup):
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            _ = model(boards, gvec)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            _ = model(boards, gvec)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return (boards.shape[0] * iters) / max(dt, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch-sizes", default="6144,12288")
    ap.add_argument("--max-decs", type=int, default=0)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    base_model = BlockfishResNet(
        in_ch=ck.get("in_ch", 8),
        g_dim=ck.get("g_dim", 61),
        channels=ck["channels"],
        blocks=ck["blocks"],
        unified=ck.get("unified", True),
        temp=ck.get("temp", 0.35),
    ).to(device)
    base_model.load_state_dict(ck["state_dict"])
    base_model.eval()
    unpacker = GPUUnpacker(order_blind=False).to(device)

    data = load_bfds0001(args.data)
    val_idx = np.where(data["is_val"])[0]
    if args.max_decs > 0:
        val_idx = val_idx[: args.max_decs]
    bs_list = [int(x) for x in args.batch_sizes.split(",") if x.strip()]

    # Build real unpacked sample batches for throughput benchmarking
    raw_pool = data["moves_raw"]
    sample_batches = {}
    for bs in bs_list:
        idx = np.arange(bs) % len(raw_pool)
        raw_t = torch.from_numpy(raw_pool[idx].copy()).to(device)
        sample_batches[bs] = unpacker(raw_t)

    print(f"=== GPU Inference Micro-Benchmark (device={device}, val_decs={len(val_idx)}, ckpt={args.ckpt}) ===", flush=True)
    v_ref = eval_val_predictions(base_model, unpacker, data, val_idx, device, torch.float32, False, False)

    configs = [("fp32_eager", torch.float32, False, False, False, None)]
    if device.type == "cuda":
        has_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
        if has_bf16:
            configs.append(("bf16_eager", torch.bfloat16, True, False, False, None))
            configs.append(("bf16_fold_nhwc", torch.bfloat16, True, True, True, None))
            if not args.skip_compile:
                configs.append(("bf16_fold_nhwc_compile", torch.bfloat16, True, True, True, "reduce-overhead"))
                configs.append(("bf16_fold_nhwc_maxauto", torch.bfloat16, True, True, True, "max-autotune-no-cudagraphs"))
        configs.append(("fp16_eager", torch.float16, True, False, False, None))
        configs.append(("fp16_fold_nhwc", torch.float16, True, True, True, None))
        if not args.skip_compile:
            configs.append(("fp16_fold_nhwc_compile", torch.float16, True, True, True, "reduce-overhead"))
            configs.append(("fp16_fold_nhwc_maxauto", torch.float16, True, True, True, "max-autotune-no-cudagraphs"))
    else:
        configs.append(("fp32_fold_nhwc", torch.float32, False, True, True, None))

    iters = 30 if device.type == "cuda" else 3
    warmup = 8 if device.type == "cuda" else 1

    for name, dt, use_amp, do_fold, do_nhwc, compile_mode in configs:
        try:
            m = copy.deepcopy(base_model).to(device).eval()
            if do_fold:
                m = fold_conv_bn_inplace(m)
            if do_nhwc:
                m = m.to(memory_format=torch.channels_last)
            eval_m = torch.compile(m, mode=compile_mode) if compile_mode is not None else m
            tputs = []
            for bs in bs_list:
                b_in, g_in = sample_batches[bs]
                bps = bench_throughput(eval_m, b_in, g_in, device, dt, use_amp, do_nhwc, warmup=warmup, iters=iters)
                tputs.append(f"B={bs}:{bps:,.0f}/s")
            # Directly verify the EXACT compiled model `eval_m` using fixed_bs=bs_list[0] (reuses compiled graph!)
            v_pred = eval_val_predictions(
                eval_m, unpacker, data, val_idx, device, dt, use_amp, do_nhwc, fixed_bs=bs_list[0]
            )
            max_d, mean_d, top1, top3 = compare_rankings(v_ref, v_pred, data, val_idx)
            print(
                f"  {name:24s} | {' | '.join(tputs)} | max|dV|={max_d:.5f} mean|dV|={mean_d:.5f} "
                f"| top1={top1:6.2f}% top3={top3:6.2f}%",
                flush=True,
            )
        except Exception as e:
            print(f"  {name:24s} | FAILED: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
