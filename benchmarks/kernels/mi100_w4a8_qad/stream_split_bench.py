# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weight-streaming GEMM with the K split forced wider than the launcher's choice.
More blocks a launch (more splits) would read faster if the kernel were latency-bound
at 1.3 wavefronts a SIMD.  It is not: the wide layers read slower with every
split.
The split is Meta's rule for the shape (``w4a8.split_k``), so this is a diagnosis, not
a lever.

    PYTHONPATH="$PWD:$PWD/../int8-aiter" HIP_VISIBLE_DEVICES=3 \\
        .venv/bin/python benchmarks/kernels/mi100_w4a8_qad/ \
        stream_split_bench.py [M [splits]]
"""

import sys

import torch

from benchmarks.kernels.mi100_w4a8_qad.stream_gemm_bench import (
    SHAPES,
    build,
    graph_us,
)
from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

assert w4a8._ext() is not None, w4a8.last_error()
torch.manual_seed(0)


def measure(name, n, k_full, k0, kl, m, splits):
    """The GEMM's time and read rate at each split of K."""
    wl, so = build(n, k_full, k0, kl)
    x = (torch.randn(m, kl, device="cuda") * 2).bfloat16()
    mt = 1 if m <= 16 else 2 if m <= 32 else 4
    codes, codes_t, scale, gsum = w4a8.quantize(x, k0, kl, mt)
    nb = wl.numel()
    row = []
    for split in splits:
        if kl // 256 < split:
            continue

        def gemm(split=split):
            return w4a8.gemm_stream(codes_t, scale, gsum, wl, so, k0, split, mt)

        t = graph_us(gemm)
        row.append(f"split {split}: {t:6.1f} us {nb / t / 1000:4.0f} GB/s")
    print(
        f"  M={m:2d} {name:8s} ({n:5d} x {kl:5d}, {nb / 1e6:5.1f} MB, mt {mt}): "
        + " | ".join(row),
        flush=True,
    )


if __name__ == "__main__":
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    split_list = (
        [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 4, 8]
    )
    for shape in SHAPES:
        measure(*shape, m, split_list)
