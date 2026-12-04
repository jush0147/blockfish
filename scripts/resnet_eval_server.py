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
        help="Inference precision (auto=bf16 on Ampere/Ada+, fp16 on T4, fp32 on CPU)",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    if device.type != "cuda" or args.dtype == "fp32":
        amp_dtype = torch.float32
        use_amp = False
    elif args.dtype == "bf16":
        amp_dtype = torch.bfloat16
        use_amp = True
    elif args.dtype == "fp16":
        amp_dtype = torch.float16
        use_amp = True
    else:
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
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
        models.append(m)
        val_ces.append(round(float(ckpt.get("val_ce", -1)), 4))
    unpacker = GPUUnpacker().to(device)

    # Warmup CUDA kernels + verify fp16 parity vs fp32 on T4 (auto-fallback to fp32 if unsafe)
    if device.type == "cuda":
        with torch.inference_mode():
            dummy = torch.randint(0, 255, (256, MOVE_BYTES), dtype=torch.uint8, device=device)
            dummy[:, 32] = 10
            dummy[:, 33] = 5
            dummy[:, 34] = 80
            dummy[:, 35:41] = dummy[:, 35:41] % 7
            dummy[:, 42:44] = 0
            b, g = unpacker(dummy)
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
                    print(f"Verified T4 fp16 Tensor Core parity: max|fp16-fp32|={max_diff:.5f}", flush=True)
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
        f"n_models={len(models)} val_ce={val_ces} resid_scale={args.resid_scale:.3f}",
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
                    if do_prof:
                        t_h = time.perf_counter()
                    raw_t = torch.from_numpy(raw_np[s:e].copy()).to(device, non_blocking=True)
                    if do_prof:
                        if is_cuda:
                            torch.cuda.synchronize()
                        t_u = time.perf_counter()
                        prof_t["h2d"] += t_u - t_h
                    boards, gvec = unpacker(raw_t)
                    if do_prof:
                        if is_cuda:
                            torch.cuda.synchronize()
                        t_f = time.perf_counter()
                        prof_t["unpack"] += t_f - t_u
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        l_sum = None
                        v_sum = None
                        for m in models:
                            l_i, v_i = m(boards, gvec)
                            if l_sum is None:
                                l_sum = l_i.float()
                                v_sum = v_i.float()
                            else:
                                l_sum = l_sum + l_i.float()
                                v_sum = v_sum + v_i.float()
                        logits = l_sum * inv_nm
                        vals = v_sum * inv_nm
                        if args.resid_scale != 1.0:
                            anchor = 1.65 * (gvec[:, 55].float() * 100.0)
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
