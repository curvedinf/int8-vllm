# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The four-half-block streaming GEMM prototype (w4a8_stream4.hip here) against
the committed kernel, bit for bit over the served shapes, then timed in a
replayed graph at the per-rank shapes of a decode step.

    PYTHONPATH="$PWD:$PWD/../int8-aiter" HIP_VISIBLE_DEVICES=3 \\
        .venv/bin/python benchmarks/kernels/mi100_w4a8_qad/stream4/ \
        stream4_test.py [bench]

``STREAM4_NOCODE=1`` builds a timing probe with the prototype's code pieces as
constants (its values are wrong; only its time means anything).
"""

import os
import sys

import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
KDIR = os.path.join(
    ROOT,
    "vllm",
    "model_executor",
    "layers",
    "quantization",
    "fractional_q4",
    "kernels",
)
NOCODE = os.environ.get("STREAM4_NOCODE", "0") == "1"
BUILD = os.path.join(ROOT, "agents", "tmp", "glimmer15", "build_stream4")
os.makedirs(BUILD, exist_ok=True)
ext = load(
    name="vllm_stream4_proto" + ("_nocode" if NOCODE else ""),
    sources=[
        os.path.join(HERE, "stream4_bindings.cpp"),
        os.path.join(KDIR, "w4a8_stream.hip"),
        os.path.join(HERE, "w4a8_stream4.hip"),
    ],
    extra_cflags=["-O2", "-Wno-attributes"],
    extra_cuda_cflags=[
        "-O2",
        "-Wno-attributes",
        "-D__HIP_PLATFORM_AMD__=1",
    ]
    + (["-DSTREAM4_NOCODE"] if NOCODE else []),
    extra_include_paths=[KDIR],
    build_directory=BUILD,
    verbose=False,
)

from vllm.model_executor.layers.quantization.fractional_q4 import w4a8  # noqa: E402

torch.manual_seed(11)
REPS = 20


def build(n, k_full, k0, kl):
    """The packed weight shard and its scales of one linear, as the layer holds them."""
    w = torch.randint(0, 256, (n, k_full // 2), device="cuda", dtype=torch.uint8)
    packed = w4a8.pack_linear_layout(w)
    so_all = w4a8.pack_scales(
        (torch.rand(n, k_full // 256, device="cuda") * 0.02).half(),
        (torch.rand(n, k_full // 256, device="cuda") * 16 - 8).half(),
    )
    b0, b1 = (0, k_full // 2) if kl == k_full else w4a8.shard_blocks(k0, kl)
    g0, g1 = k0 // 256, (k0 + kl + 255) // 256
    return packed[:, b0:b1].contiguous(), so_all[g0:g1, :].contiguous()


# (name, N, the full row, k0, this rank's slice): the served shapes, both nibble
# parities of a shard start (o_proj and down at each rank of TP4)
SHAPES = [
    ("qkv", 1280, 6656, 0, 6656),
    ("gate", 1024, 6656, 0, 6656),
    ("gate_up", 9984, 6656, 0, 6656),
    ("lm_head", 50512, 6656, 0, 6656),
]
SHAPES += [(f"o_proj r{r}", 6656, 4096, r * 1024, 1024) for r in range(4)]
SHAPES += [(f"down r{r}", 6656, 19968, r * 4992, 4992) for r in range(4)]
ROW_COUNTS = (1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 18, 24, 31, 32)
BENCH_ROWS = (8, 16, 32)


def quantize(x, k0, kl):
    m = x.shape[0]
    mt = 1 if m <= 16 else 2 if m <= 32 else 4
    return (*w4a8.quantize(x, k0, kl, mt), mt)


def check(name, n, k_full, k0, kl):
    """Both kernels on every row count: the committed one's bits or a mismatch."""
    bad = cases = 0
    wl, so = build(n, k_full, k0, kl)
    split = w4a8.split_k(n, kl, k0)
    for m in ROW_COUNTS:
        x = (
            torch.randn(m, kl, device="cuda")
            * 10 ** torch.empty(m, 1, device="cuda").uniform_(-2, 2)
        ).bfloat16()
        codes, codes_t, scale, gsum, mt = quantize(x, k0, kl)
        y_o = ext.gemm_stream_orig(codes_t, scale, gsum, wl, so, k0, split, mt)
        y_x = ext.gemm_stream4(codes_t, scale, gsum, wl, so, k0, split, mt)
        cases += 1
        if not torch.equal(y_o.view(torch.int16), y_x.view(torch.int16)):
            bad += 1
            d = (y_o.view(torch.int16) != y_x.view(torch.int16)).sum().item()
            print(
                f"  MISMATCH {name} M={m}: {d} of {y_o.numel()} values differ, "
                f"max |d| {(y_o.float() - y_x.float()).abs().max().item():.3e}"
            )
    return bad, cases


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


def bench(m):
    """A layer's five linears (and the lm_head), both kernels, in a replayed graph."""
    tot_o = tot_x = tot_b = 0.0
    rows = []
    for name, n, k_full, k0, kl in SHAPES[:3] + SHAPES[4:5] + SHAPES[8:9]:
        wl, so = build(n, k_full, k0, kl)
        x = (torch.randn(m, kl, device="cuda")).bfloat16()
        codes, codes_t, scale, gsum, mt = quantize(x, k0, kl)
        split = w4a8.split_k(n, kl, k0)

        def orig(
            codes_t=codes_t,
            scale=scale,
            gsum=gsum,
            wl=wl,
            so=so,
            mt=mt,
            k0=k0,
            split=split,
        ):
            return ext.gemm_stream_orig(codes_t, scale, gsum, wl, so, k0, split, mt)

        def new(
            codes_t=codes_t,
            scale=scale,
            gsum=gsum,
            wl=wl,
            so=so,
            mt=mt,
            k0=k0,
            split=split,
        ):
            return ext.gemm_stream4(codes_t, scale, gsum, wl, so, k0, split, mt)

        t_o, t_x = graph_us(orig), graph_us(new)
        nb = wl.numel()
        tot_o += t_o
        tot_x += t_x
        tot_b += nb
        rows.append(
            f"{name.split()[0]} {t_o:6.1f} -> {t_x:6.1f} "
            f"({nb / t_o / 1000:4.0f} -> {nb / t_x / 1000:4.0f} GB/s)"
        )
    print(f"  M={m:2d}: " + " | ".join(rows))
    print(
        f"        a layer's five linears: {tot_o:6.1f} -> {tot_x:6.1f} us "
        f"({tot_b / tot_o / 1000:4.0f} -> {tot_b / tot_x / 1000:4.0f} GB/s); "
        f"a forward's 52 layers: {52 * tot_o / 1000:4.1f} -> "
        f"{52 * tot_x / 1000:4.1f} ms"
    )


if __name__ == "__main__":
    assert w4a8._ext() is not None, w4a8.last_error()
    bad = cases = 0
    if not NOCODE:
        for shape in SHAPES:
            b, c = check(*shape)
            bad += b
            cases += c
        print(
            f"RESULT the four-half-block streaming GEMM against the committed kernel: "
            f"{cases} cases ({len(SHAPES)} shapes x {len(ROW_COUNTS)} row counts), "
            + ("ALL IDENTICAL" if bad == 0 else f"{bad} MISMATCHES")
        )
    if "bench" in sys.argv:
        for m in BENCH_ROWS:
            bench(m)
