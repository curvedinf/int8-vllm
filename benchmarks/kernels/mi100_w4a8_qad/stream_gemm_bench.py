# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weight-streaming GEMM at decode's per-rank shapes on one idle card, timed in a
replayed graph: microseconds a call and the weight-read bandwidth, against a copy of
the same bytes (read + write counted).

    PYTHONPATH="$PWD:$PWD/../int8-aiter" HIP_VISIBLE_DEVICES=3 \\
        .venv/bin/python benchmarks/kernels/mi100_w4a8_qad/stream_gemm_bench.py [M ...]
"""

import sys

import torch

from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

assert w4a8._ext() is not None, w4a8.last_error()
torch.manual_seed(0)
REPS = 20


def graph_us(fn):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(REPS):
            fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(10):
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / REPS * 1000)
    return sorted(ts)[5]


def build(n, k_full, k0, k_local):
    w = torch.randint(0, 256, (n, k_full // 2), device="cuda", dtype=torch.uint8)
    packed = w4a8.pack_linear_layout(w)
    so_all = w4a8.pack_scales(
        (torch.rand(n, k_full // 256, device="cuda") * 0.01).half(),
        (torch.rand(n, k_full // 256, device="cuda") * 8).half(),
    )
    b0, b1 = (0, k_full // 2) if k_local == k_full else w4a8.shard_blocks(k0, k_local)
    g0, g1 = k0 // 256, (k0 + k_local + 255) // 256
    return packed[:, b0:b1].contiguous(), so_all[g0:g1, :].contiguous()


# (name, n, the full row, this rank's slice): rank 0's slices at TP4
SHAPES = (
    ("qkv", 1280, 6656, 0, 6656),
    ("gate", 1024, 6656, 0, 6656),
    ("o_proj", 6656, 4096, 0, 1024),
    ("gate_up", 9984, 6656, 0, 6656),
    ("down", 6656, 19968, 0, 4992),
    ("lm_head", 50512, 6656, 0, 6656),
)


def measure(name, n, k_full, k0, kl, m):
    """One line: the GEMM's time and read rate, the launcher's split, a copy of
    the bytes."""
    wl, so = build(n, k_full, k0, kl)
    x = (torch.randn(m, kl, device="cuda") * 2).bfloat16()
    mt = 1 if m <= 16 else 2 if m <= 32 else 4
    codes, codes_t, scale, gsum = w4a8.quantize(x, k0, kl, mt)
    split = w4a8.split_k(n, kl, k0)

    def gemm():
        return w4a8.gemm_stream(codes_t, scale, gsum, wl, so, k0, split, mt)

    tg = graph_us(gemm)
    dst = torch.empty_like(wl)
    nbytes = wl.numel()
    tc = graph_us(lambda: dst.copy_(wl))
    return tg, nbytes, tc, split


if __name__ == "__main__":
    for m in [int(a) for a in sys.argv[1:]] or [4, 16, 64]:
        total_us = 0.0
        total_bytes = 0
        rows = []
        for shape in SHAPES:
            tg, nbytes, tc, split = measure(*shape, m)
            total_us += tg
            total_bytes += nbytes
            rows.append(
                f"{shape[0]} {tg:5.1f}us {nbytes / tg / 1000:4.0f}GB/s"
                f"(split {split}, copy {2 * nbytes / tc / 1000:4.0f})"
            )
        print(f"  M={m:2d}: " + " | ".join(rows))
        print(
            f"        the six tensors together {total_us:6.1f} us for "
            f"{total_bytes / 1e6:4.1f} MB = {total_bytes / total_us / 1000:4.0f} GB/s"
            " (the lm_head is read once a step, the other five once a layer)"
        )
