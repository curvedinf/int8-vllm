# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's RMSNorm in eager torch's arithmetic:
``(x.float() * rsqrt(x.float().pow(2).mean(-1) + eps)) * (w.float() + off)``
rounded to BF16.

Eager torch runs that as ten kernels a call, four calls a layer (and thirteen
for the two QK-norms). ``rms_norm`` does it in one HIP kernel wherever ATen's
reduction keeps a row in one warp, reproducing the row sum's order, the mean's
factor and the same ``rsqrt``: bit-identical to the eager chain, scales
included (tests/quantization/test_fractional_q4.py). Elsewhere, and without
the gfx908 extension, it is the eager chain over ``rms_norm_apply``, which does
the elementwise half in one pass and leaves the reduction to torch (ROCm's
``rsqrt`` is the correctly rounded value; Triton's differs by one unit on
about a tenth of inputs).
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


def row_lanes(n: int, rows: int) -> int | None:
    """The threads ATen's reduction gives a row of a contiguous ``[rows, n]``
    FP32 ``mean(-1)`` on this platform (Reduce.cuh, ``setReduceConfig``), when
    that keeps the row in one warp of one block; ``None`` where torch splits
    the row across warps or blocks, hands it more than 64 threads (fewer than
    8 rows of 512 or more float4s) or does not vectorize it. The kernel
    reproduces the vectorized single-warp case:

    - ``dim0 = n // 4`` vectors a row (vectorized from ``n >= 128``);
    - ``block_width = min(last_pow2(dim0), warp_size = 64)`` threads split
      them, ``block_height = min(last_pow2(rows), 512 // block_width)`` rows a
      block, the width revisited as ``min(last_pow2(dim0), 512 // block_height)``;
    - across warps when ``ceil(n / block_width) >= min(16 * block_height, 256)``.
    """
    if n < 128 or n % 4 != 0 or rows < 1:
        return None
    dim0 = n // 4
    dim0_pow2 = min(1 << (dim0.bit_length() - 1), 512)
    dim1_pow2 = 1 << (rows.bit_length() - 1) if rows < 512 else 512
    block_width = min(dim0_pow2, 64)
    block_height = min(dim1_pow2, 512 // block_width)
    block_width = min(dim0_pow2, 512 // block_height)
    if -(-n // block_width) >= min(16 * block_height, 256):
        return None
    return block_width if block_width in (32, 64) else None


def _extension():
    """The gfx908 extension holding the kernel, or ``None`` (not built, or
    disabled with ``VLLM_GLMIMMER_W4A8=0``)."""
    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

    return w4a8._ext() if w4a8._ENABLED else None


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    weight_offset: float = 0.0,
    eps: float = 1e-6,
    scale: float | None = None,
) -> torch.Tensor:
    """``(x.float() * rsqrt(x.float().pow(2).mean(-1) + eps)) * (w.float() +
    weight_offset)`` in x's dtype, then ``* scale`` if one is given (the
    attention's q scale: a second rounding, as the eager multiply does).
    ``x`` is ``[..., N]`` with contiguous columns; ``weight`` is ``[N]`` or
    ``None`` for the weightless norm. One kernel where ``row_lanes`` knows
    torch's row layout, the eager chain elsewhere: the same values either way.
    """
    if x.dim() < 2 or x.stride(-1) != 1 or x.dtype != torch.bfloat16:
        return _eager(x, weight, weight_offset, eps, scale)
    n = x.shape[-1]
    if x.dim() == 3:
        heads = x.shape[1]
        view = x.reshape(-1, heads, n) if x.dim() > 3 else x
    else:
        heads = 1
        view = x.reshape(-1, n)
    if (
        view.data_ptr() != x.data_ptr()
    ):  # not a view: torch would copy; eager does the same
        return _eager(x, weight, weight_offset, eps, scale)
    rows = view.shape[0] * heads
    if rows == 0:
        return torch.empty_like(x)
    # the kernel loads pairs of BF16x2: a BF16 weight, rows that start 8-byte
    # aligned, strides that are multiples of four elements
    kernel = (
        (weight is None or (weight.dtype == torch.bfloat16 and weight.is_contiguous()))
        and x.data_ptr() % 8 == 0
        and view.stride(0) % 4 == 0
        and (heads == 1 or view.stride(1) % 4 == 0)
        and (weight is None or weight.data_ptr() % 8 == 0)
    )
    lanes = row_lanes(n, rows) if kernel else None
    ext = _extension() if lanes is not None else None
    if ext is None:
        return _eager(x, weight, weight_offset, eps, scale)
    out = ext.rms_norm(
        view,
        weight if weight is not None else torch.Tensor(),
        weight_offset,
        eps,
        lanes,
        0.0 if scale is None else scale,
        torch.Tensor(),
    )
    return out.reshape(x.shape)


def rms_norm_add_norm(
    h: torch.Tensor, r: torch.Tensor, norm_a, norm_b
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """A decoder layer's boundary in one kernel: ``y = norm_a(h)``, the new
    residual stream ``s = r + y`` (torch's BF16 add) and ``z = norm_b(s)``,
    each norm ``rms_norm``'s arithmetic with its own weight, offset and eps.
    ``h`` and ``r`` are contiguous BF16 ``[rows, N]``; ``norm_a`` and
    ``norm_b`` are ``MuseGlimmerRMSNorm`` modules. Returns ``(z, s)``, or
    ``None`` where the kernel does not apply (the caller runs the eager
    steps)."""
    if (
        h.dtype != torch.bfloat16
        or r.dtype != torch.bfloat16
        or h.device != r.device
        or h.dim() != 2
        or h.shape != r.shape
        or not h.is_contiguous()
        or not r.is_contiguous()
        or h.shape[0] == 0
        or h.data_ptr() % 8
        or r.data_ptr() % 8
    ):
        return None
    n, rows = h.shape[1], h.shape[0]
    weights, offsets, epsilons = [], [], []
    for norm in (norm_a, norm_b):
        w = getattr(norm, "weight", None) if norm.with_scale else None
        if w is not None and not (
            w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.numel() == n
            and w.device == h.device
            and w.data_ptr() % 8 == 0
        ):
            return None
        weights.append(w)
        offsets.append(norm.weight_offset)
        epsilons.append(norm.eps)
    lanes = row_lanes(n, rows)
    if lanes is None or (n // 4) % lanes or (n // 4) // lanes > 32:
        return None
    ext = _extension()
    if ext is None:
        return None
    return ext.rms_norm_add_norm(
        h,
        r,
        weights[0] if weights[0] is not None else torch.Tensor(),
        offsets[0],
        epsilons[0],
        weights[1] if weights[1] is not None else torch.Tensor(),
        offsets[1],
        epsilons[1],
        lanes,
    )


def _eager(x, weight, weight_offset, eps, scale):
    """The chain in torch: the row statistics, then the elementwise half."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = rms_norm_apply(x, rstd, weight, weight_offset)
    return out if scale is None else out * scale
