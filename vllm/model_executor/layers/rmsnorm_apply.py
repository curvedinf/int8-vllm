# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply a precomputed RMSNorm scale: the elementwise half of a norm whose
reduction stays torch's.

Muse Glimmer's RMSNorm in eager torch is
``(x.float() * rsqrt(x.float().pow(2).mean(-1) + eps)) * (w.float() + off)``
rounded to BF16: ten kernels per call, four calls per layer. The per-row
part (``float``, ``pow``, ``mean``, ``rsqrt``) is left to torch so that the
sum keeps its order and the reciprocal square root keeps torch's rounding
(ROCm's ``rsqrt`` is the correctly rounded value; Triton's differs by one
unit on about a tenth of inputs). This kernel does the other five ops in
one pass with the same arithmetic per element: two FP32 multiplies in the
eager order and one round to BF16. Its output is bit-identical to the
eager chain (tests/quantization/test_fractional_q4.py).
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _rms_apply_kernel(
    x_ptr,
    rstd_ptr,
    weight_ptr,
    out_ptr,
    offset,
    stride_x,
    stride_out,
    N,
    BLOCK: tl.constexpr,
    WITH_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    rstd = tl.load(rstd_ptr + row)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    out = x.to(tl.float32) * rstd
    if WITH_SCALE:
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
        out = out * (weight.to(tl.float32) + offset)
    tl.store(out_ptr + row * stride_out + cols, out.to(x.dtype), mask=mask)


def rms_norm_apply(
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor | None,
    weight_offset: float = 0.0,
) -> torch.Tensor:
    """``x.float() * rstd`` (then ``* (weight.float() + weight_offset)``),
    rounded to x's dtype, exactly as the eager chain does it elementwise.
    ``rstd`` is ``[rows]`` FP32, torch's ``rsqrt`` of the mean square plus
    eps (the eager chain's ``[rows, 1]`` works as is); ``weight`` ``[N]`` or
    ``None`` for the weightless norm."""
    rows, n = x.reshape(-1, x.shape[-1]).shape
    x2 = x.reshape(rows, n)  # a view for a contiguous input
    out = torch.empty_like(x2)
    if rows == 0:
        return out.reshape(x.shape)
    _rms_apply_kernel[(rows,)](
        x2,
        rstd.reshape(-1, 1),
        weight if weight is not None else x2,
        out,
        weight_offset,
        x2.stride(0),
        out.stride(0),
        n,
        BLOCK=triton.next_power_of_2(n),
        WITH_SCALE=weight is not None,
        num_warps=8 if n >= 4096 else 4,
    )
    return out.reshape(x.shape)
