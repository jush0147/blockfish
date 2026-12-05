#!/usr/bin/env python3
"""
High-throughput Unix-socket GPU batch evaluator for BlockfishResNet.
Shares the exact GPUUnpacker and BlockfishResNet from scripts/train_resnet.py
so there is ZERO feature skew between training and inference.

Binary protocol (little-endian):
  Request : <u32 N> followed by N * 44 bytes (BFDS0001 MoveRec)
            N == 0          -> close client connection
            N == 0xFFFFFFFF -> shut down server cleanly
  Response: N * 8 bytes (<f32 logit, f32 val> interleaved)

Usage:
    python3 scripts/resnet_eval_server.py \
        --ckpt /tmp/resnet_v1_c96b6.pt \
        --sock /tmp/blockfish_resnet.sock
"""
import argparse
import os
import queue
import socket
import struct
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_resnet import BlockfishResNet, GPUUnpacker, MOVE_BYTES
from train_hybrid_resnet import BlockfishHybridResNet


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:], n - got)
        if r == 0:
            raise EOFError("Client disconnected mid-packet")
        got += r
    return bytes(buf)


def fold_conv_bn_inplace(model):
    """Fold Conv2d + BatchNorm2d pairs in stem and FiLMResBlocks into fused Conv2d."""
    import torch.nn as nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    if hasattr(model, "stem") and len(model.stem) >= 3:
        if isinstance(model.stem[0], nn.Conv2d) and isinstance(model.stem[1], nn.BatchNorm2d):
            fused = fuse_conv_bn_eval(model.stem[0], model.stem[1])
            model.stem = nn.Sequential(fused, model.stem[2])
    if hasattr(model, "res_blocks"):
        for blk in model.res_blocks:
            if isinstance(getattr(blk, "conv1", None), nn.Conv2d) and isinstance(getattr(blk, "bn1", None), nn.BatchNorm2d):
                blk.conv1 = fuse_conv_bn_eval(blk.conv1, blk.bn1)
                blk.bn1 = nn.Identity()
            if isinstance(getattr(blk, "conv2", None), nn.Conv2d) and isinstance(getattr(blk, "bn2", None), nn.BatchNorm2d):
                blk.conv2 = fuse_conv_bn_eval(blk.conv2, blk.bn2)
                blk.bn2 = nn.Identity()
    return model


def pick_bucket(n: int, buckets: list) -> int:
    for b in buckets:
        if n <= b:
            return b
    return buckets[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sock", default="/tmp/blockfish_resnet.sock")
    ap.add_argument("--max-chunk", type=int, default=8192)
    ap.add_argument(
        "--resid-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to residual V(s') - 1.65*rem_g at inference (1.0=unchanged)",
    )
    ap.add_argument(
        "--profile",
        action="store_true",
        help="Measure exact GPU-side stage times (idle, concat, H2D, unpack, forward, D2H) and print on shutdown",
    )
    ap.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Inference precision (auto=fp16 on CUDA for 8x finer precision than bf16, fp32 on CPU)",
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Enable Conv+BN folding, channels_last (NHWC), and bucketed torch.compile(mode=reduce-overhead) on CUDA",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" or args.dtype == "fp32":
        amp_dtype = torch.float32
        use_amp = False
    elif args.dtype == "bf16":
        amp_dtype = torch.bfloat16
        use_amp = True
    else:
        # Run #100 proved fp16 has 7.8x lower Value error & 99.86% top1 agreement vs bf16's 98.79%
        amp_dtype = torch.float16
        use_amp = True

    ckpt_paths = [p.strip() for p in args.ckpt.split(",") if p.strip()]
    models = []
    val_ces = []
    for cp in ckpt_paths:
        ckpt = torch.load(cp, map_location=device, weights_only=True)
        arch = ckpt.get("arch", "resnet")
        if arch == "hybrid_v1":
            m = BlockfishHybridResNet(
                in_ch=ckpt.get("in_ch", 8),
                g_dim=ckpt.get("g_dim", 61),
                channels=ckpt["channels"],
                blocks=ckpt["blocks"],
                max_delta=ckpt.get("max_delta", 12.0),
                temp=ckpt.get("temp", 0.5),
            ).to(device)
        else:
            m = BlockfishResNet(
                in_ch=ckpt.get("in_ch", 8),
                g_dim=ckpt.get("g_dim", 61),
                channels=ckpt["channels"],
                blocks=ckpt["blocks"],
                unified=ckpt.get("unified", False),
                temp=ckpt.get("temp", 0.4),
            ).to(device)
        m.load_state_dict(ckpt["state_dict"], strict=False)
        m.eval()
        if args.fast:
            m = fold_conv_bn_inplace(m)
            m = m.to(memory_format=torch.channels_last)
        models.append(m)
        val_ces.append(round(float(ckpt.get("val_ce", -1)), 4))
    unpacker = GPUUnpacker().to(device)

    use_nhwc = args.fast
    compile_buckets = []
    if args.fast and device.type == "cuda":
        raw_buckets = [2048, 4096, 8192, 12288, 16384]
        compile_buckets = [b for b in raw_buckets if b < args.max_chunk] + [args.max_chunk]

    # Warmup CUDA kernels + verify fp16 parity vs fp32 (auto-fallback to fp32 if unsafe)
    if device.type == "cuda":
        with torch.inference_mode():
            dummy = torch.randint(0, 255, (256, MOVE_BYTES), dtype=torch.uint8, device=device)
            dummy[:, 32] = 10
            dummy[:, 33] = 5
            dummy[:, 34] = 80
            dummy[:, 35:41] = dummy[:, 35:41] % 7
            dummy[:, 42:44] = 0
            b, g = unpacker(dummy)
            if use_nhwc:
                b = b.to(memory_format=torch.channels_last)
            if amp_dtype == torch.float16:
                _, v32 = models[0](b, g)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                    _, v16 = models[0](b, g)
                v16f = v16.float()
                max_diff = float((v16f - v32.float()).abs().max().item()) if torch.isfinite(v16f).all() else 999.0
                if max_diff > 0.10:
                    print(f"WARN: fp16 max_diff={max_diff:.4f} > 0.10, falling back to float32", flush=True)
                    amp_dtype = torch.float32
                    use_amp = False
                else:
                    print(f"Verified fp16 Tensor Core parity: max|fp16-fp32|={max_diff:.5f}", flush=True)
            if args.fast:
                try:
                    compiled = [torch.compile(m, mode="reduce-overhead") for m in models]
                    for bsz in compile_buckets:
                        db = torch.zeros((bsz, 8, 16, 10), dtype=torch.float32, device=device)
                        if use_nhwc:
                            db = db.to(memory_format=torch.channels_last)
                        dg = torch.zeros((bsz, 61), dtype=torch.float32, device=device)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            for _ in range(2):
                                acc = None
                                for cm in compiled:
                                    torch.compiler.cudagraph_mark_step_begin()
                                    li, _ = cm(db, dg)
                                    lf = li.float().clone() if len(compiled) > 1 else li.float()
                                    acc = lf if acc is None else (acc + lf)
                                _ = acc
                    models = compiled
                    print(f"Enabled --fast: BN-fold + NHWC + torch.compile(reduce-overhead) buckets={compile_buckets}", flush=True)
                except Exception as e:
                    print(f"WARN: torch.compile failed ({type(e).__name__}: {e}); using BN-fold + NHWC eager", flush=True)
                    compile_buckets = []
            else:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    for m in models:
                        _ = m(b, g)
        torch.cuda.synchronize()

    if os.path.exists(args.sock):
        os.unlink(args.sock)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.sock)
    srv.listen(32)
    srv.settimeout(0.5)
    print(
        f"resnet_eval_server READY on {args.sock} | device={device} ({amp_dtype}) | "
        f"n_models={len(models)} val_ce={val_ces} resid_scale={args.resid_scale:.3f} fast={args.fast}",
        flush=True,
    )

    total_batches = 0
    total_boards = 0
    total_items = 0
    t_start = time.time()
    shutdown_ev = threading.Event()
    req_q: "queue.Queue" = queue.Queue()
    prof_t = {
        "idle": 0.0,
        "concat": 0.0,
        "h2d": 0.0,
        "unpack": 0.0,
        "fwd": 0.0,
        "d2h": 0.0,
    }
    batch_sizes = []
    do_prof = args.profile
    is_cuda = device.type == "cuda"

    def gpu_worker():
        try:
            _gpu_worker_body()
        except Exception:
            import traceback
            traceback.print_exc()
            shutdown_ev.set()
            os._exit(1)

    def _gpu_worker_body():
        nonlocal total_batches, total_boards, total_items
        inv_nm = 1.0 / len(models)
        while not shutdown_ev.is_set() or not req_q.empty():
            t0 = time.perf_counter() if do_prof else 0.0
            try:
                first = req_q.get(timeout=0.1)
            except queue.Empty:
                if do_prof:
                    prof_t["idle"] += time.perf_counter() - t0
                continue
            if do_prof:
                prof_t["idle"] += time.perf_counter() - t0
            if first is None:
                break
            t_c = time.perf_counter() if do_prof else 0.0
            items = [first]
            total_n = first[0].shape[0]
            while total_n < args.max_chunk:
                try:
                    nxt = req_q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    shutdown_ev.set()
                    break
                items.append(nxt)
                total_n += nxt[0].shape[0]

            if len(items) == 1:
                raw_np = items[0][0]
            else:
                raw_np = np.concatenate([it[0] for it in items], axis=0)
            if do_prof:
                prof_t["concat"] += time.perf_counter() - t_c
                batch_sizes.append(raw_np.shape[0])

            n = raw_np.shape[0]
            out = np.empty((n, 2), dtype=np.float32)
            with torch.inference_mode():
                for s in range(0, n, args.max_chunk):
                    e = min(s + args.max_chunk, n)
                    real_n = e - s
                    if do_prof:
                        t_h = time.perf_counter()
                    chunk_np = raw_np[s:e]
                    if compile_buckets:
                        bsz = pick_bucket(real_n, compile_buckets)
                        if bsz > real_n:
                            pad_np = np.zeros((bsz, MOVE_BYTES), dtype=np.uint8)
                            pad_np[:real_n] = chunk_np
                            chunk_np = pad_np
                        else:
                            chunk_np = chunk_np.copy()
                    else:
                        chunk_np = chunk_np.copy()
                    raw_t = torch.from_numpy(chunk_np).to(device, non_blocking=True)
                    if do_prof:
                        if is_cuda:
                            torch.cuda.synchronize()
                        t_u = time.perf_counter()
                        prof_t["h2d"] += t_u - t_h
                    boards, gvec = unpacker(raw_t)
                    if use_nhwc:
                        boards = boards.to(memory_format=torch.channels_last)
                    if do_prof:
                        if is_cuda:
                            torch.cuda.synchronize()
                        t_f = time.perf_counter()
                        prof_t["unpack"] += t_f - t_u
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        l_sum = None
                        v_sum = None
                        need_clone = is_cuda and bool(compile_buckets) and len(models) > 1
                        for m in models:
                            if is_cuda and compile_buckets:
                                torch.compiler.cudagraph_mark_step_begin()
                            l_i, v_i = m(boards, gvec)
                            l_f = l_i.float().clone() if need_clone else l_i.float()
                            v_f = v_i.float().clone() if need_clone else v_i.float()
                            if l_sum is None:
                                l_sum = l_f
                                v_sum = v_f
                            else:
                                l_sum = l_sum + l_f
                                v_sum = v_sum + v_f
                        logits = (l_sum * inv_nm)[:real_n]
                        vals = (v_sum * inv_nm)[:real_n]
                        if args.resid_scale != 1.0:
                            anchor = 1.65 * (gvec[:real_n, 55].float() * 100.0)
                            vals = anchor + args.resid_scale * (vals - anchor)
                    if do_prof:
                        if is_cuda:
                            torch.cuda.synchronize()
                        t_d = time.perf_counter()
                        prof_t["fwd"] += t_d - t_f
                    out[s:e, 0] = logits.cpu().numpy()
                    out[s:e, 1] = vals.cpu().numpy()
                    if do_prof:
                        prof_t["d2h"] += time.perf_counter() - t_d

            t_r = time.perf_counter() if do_prof else 0.0
            off = 0
            for raw_i, ev, box in items:
                ni = raw_i.shape[0]
                box.append(out[off : off + ni].tobytes())
                off += ni
                ev.set()
            if do_prof:
                prof_t["d2h"] += time.perf_counter() - t_r
            total_batches += 1
            total_boards += n
            total_items += len(items)

    def handle_client(conn: socket.socket):
        with conn:
            try:
                while not shutdown_ev.is_set():
                    hdr = conn.recv(4)
                    if not hdr or len(hdr) < 4:
                        break
                    (n,) = struct.unpack("<I", hdr)
                    if n == 0:
                        break
                    if n == 0xFFFFFFFF:
                        shutdown_ev.set()
                        req_q.put(None)
                        break
                    raw_bytes = recv_exact(conn, n * MOVE_BYTES)
                    raw_np = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n, MOVE_BYTES)
                    ev = threading.Event()
                    box = []
                    req_q.put((raw_np, ev, box))
                    ev.wait()
                    conn.sendall(box[0])
            except (EOFError, BrokenPipeError, ConnectionResetError):
                pass

    wt = threading.Thread(target=gpu_worker, daemon=True)
    wt.start()
    client_threads = []

    try:
        while not shutdown_ev.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            ct = threading.Thread(target=handle_client, args=(conn,), daemon=True)
            ct.start()
            client_threads.append(ct)
    finally:
        shutdown_ev.set()
        req_q.put(None)
        wt.join(timeout=5.0)
        srv.close()
        if os.path.exists(args.sock):
            os.unlink(args.sock)
        dt = max(time.time() - t_start, 1e-3)
        print(
            f"resnet_eval_server SHUTDOWN | batches={total_batches} boards={total_boards:,} "
            f"({total_boards/dt:,.0f} boards/s)",
            flush=True,
        )
        if do_prof and total_batches > 0:
            active = prof_t["concat"] + prof_t["h2d"] + prof_t["unpack"] + prof_t["fwd"] + prof_t["d2h"]
            tot_w = active + prof_t["idle"]
            bs_arr = np.array(batch_sizes, dtype=np.int64)
            print("=== PYTHON GPU SERVER PROFILE ===", flush=True)
            print(
                f"  Wall={dt:.2f}s | WorkerActive={active:.2f}s ({100*active/max(tot_w,1e-6):.1f}%) "
                f"| WorkerIdle={prof_t['idle']:.2f}s ({100*prof_t['idle']/max(tot_w,1e-6):.1f}%)",
                flush=True,
            )
            print(
                f"  Batches={total_batches} (avg_coalesce={total_items/total_batches:.2f} reqs/batch) "
                f"| batch_size: min={bs_arr.min()} p50={int(np.median(bs_arr))} mean={bs_arr.mean():.1f} max={bs_arr.max()}",
                flush=True,
            )
            print(
                f"  Active throughput: {total_boards/max(active,1e-6):,.0f} boards/s "
                f"(fwd-only: {total_boards/max(prof_t['fwd'],1e-6):,.0f} boards/s)",
                flush=True,
            )
            for k, label in [
                ("concat", "1. Coalesce + concat"),
                ("h2d", "2. Copy + H2D transfer"),
                ("unpack", "3. GPUUnpacker"),
                ("fwd", "4. Model forward"),
                ("d2h", "5. D2H + tobytes"),
            ]:
                v = prof_t[k]
                print(
                    f"  {label:<24s}: {v:7.2f}s ({100*v/max(active,1e-6):5.1f}% of active | {100*v/max(tot_w,1e-6):5.1f}% of wall)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
