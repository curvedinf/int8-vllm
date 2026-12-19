# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference arithmetic for Meta's ``fractional_q4`` checkpoints.

Muse Glimmer 1.5 30B INT4 and its DFlash-2 assistant store uint4 codes with
FP16 group metadata. Every function here is a port of the eager reference in
``examples/models/muse-glimmer`` of pytorch/executorch (BSD-3-Clause,
Copyright (c) Meta Platforms, Inc. and affiliates):

* ``model/torchao_8da4w_reference.py``: ``Int4WeightInt8ActTensor._rows``,
  ``quantize_per_token_int8``, ``_packed_linear`` and ``_packed_embedding``
* ``model/model.py``: ``fractional_q4_qdq`` (the K/V fake quantization)
* the checkpoints' ``packed_quant_config.json``: the ``Q4_1`` and ``Q8_0``
  vision dequantization

They run as plain torch ops. The packed kernels and loaders in this package
must match them bit for bit on operands: weights, activation codes and scales,
embedding rows and K/V values. The only permitted difference anywhere is the
summation order inside a GEMM.
"""

import torch

FRACTIONAL_GROUP_SIZE = 256
VISION_GROUP_SIZE = 32
KV_FQ4_GROUP_SIZE = 32


def unpack_uint4(codes: torch.Tensor) -> torch.Tensor:
    """uint8 ``[N, K // 2]`` to int32 codes ``[N, K]`` in ``[0, 15]``.

    The low nibble of each byte is the even column (``low_nibble_even_col``).
    """
    return torch.stack(
        ((codes & 0x0F).to(torch.int32), (codes >> 4).to(torch.int32)), dim=-1
    ).flatten(-2)


def dequant_rows(
    codes: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    group_size: int = FRACTIONAL_GROUP_SIZE,
) -> torch.Tensor:
    """BF16 ``[N, K]``: ``((q + offset) * scale)`` in FP32, rounded once.

    ``codes`` is uint8 ``[N, K // 2]``; ``scale`` and ``offset`` are FP16
    ``[N, K // group_size]``.
    """
    q = unpack_uint4(codes).unflatten(-1, (scale.shape[1], group_size))
    return (
        ((q.float() + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1))
        .flatten(-2)
        .bfloat16()
    )


def dequant_affine_rows(
    codes: torch.Tensor,
    scale: torch.Tensor,
    minimum: torch.Tensor,
    group_size: int = VISION_GROUP_SIZE,
) -> torch.Tensor:
    """BF16 ``[N, K]`` for the vision ``int4_affine`` (``Q4_1``) layout.

    ``(q * scale + min)`` in FP32: a multiply, then an add.
    """
    q = unpack_uint4(codes).unflatten(-1, (scale.shape[1], group_size))
    return (
        (q.float() * scale.float().unsqueeze(-1) + minimum.float().unsqueeze(-1))
        .flatten(-2)
        .bfloat16()
    )


def dequant_sym_rows(
    codes: torch.Tensor,
    scale: torch.Tensor,
    group_size: int = VISION_GROUP_SIZE,
) -> torch.Tensor:
    """BF16 ``[N, K]`` for the vision ``int8_symmetric`` (``Q8_0``) layout.

    ``codes`` is int8 ``[N, K]``; ``scale`` is FP16 ``[N, K // group_size]``.
    """
    q = codes.float().unflatten(-1, (scale.shape[1], group_size))
    return (q * scale.float().unsqueeze(-1)).flatten(-2).bfloat16()


def quantize_per_token_int8(
    x: torch.Tensor, amax: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token INT8 quantization of ``x`` rounded to BF16.

    Returns integer-valued FP32 codes in ``[-127, 127]`` and the FP16-rounded
    scale as FP32 ``[..., 1]``. The scale multiplies the row amax by
    ``FP32(1 / 127)``; codes use true division by the scale and round half to
    even. ``amax`` supplies the full-row amax when ``x`` is a tensor-parallel
    row shard.
    """
    x = x.bfloat16().float()
    if amax is None:
        amax = x.abs().amax(-1, keepdim=True)
    scale = (amax * (1 / 127)).clamp_min(2**-24)
    scale = scale.half().float()
    return (x / scale).round().clamp(-127, 127), scale


def fake_quant_per_token_int8(
    x: torch.Tensor, amax: torch.Tensor | None = None
) -> torch.Tensor:
    """BF16 ``(codes * scale)``: the activation a QAD linear consumes."""
    codes, scale = quantize_per_token_int8(x, amax)
    return (codes * scale).bfloat16()


def packed_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """The eager 8da4w linear: per-token INT8 fake quant, then BF16 GEMM in
    128-row tiles against the dequantized rows."""
    x = fake_quant_per_token_int8(x)
    tiles = []
    for i in range(0, codes.shape[0], 128):
        rows = slice(i, i + 128)
        b = None if bias is None else bias[rows].bfloat16()
        tiles.append(
            torch.nn.functional.linear(
                x, dequant_rows(codes[rows], scale[rows], offset[rows]), b
            )
        )
    return torch.cat(tiles, dim=-1)


def tiled_gemm_bf16(
    x: torch.Tensor,
    codes: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor | None,
    dequant,
    bias: torch.Tensor | None = None,
    rows_per_tile: int = 128,
) -> torch.Tensor:
    """BF16 GEMM against dequantized rows built 128 rows at a time.

    The same operands as ``F.linear(x, dequant(codes, first, second))``; the
    tiling only bounds the memory an oracle run needs.
    """
    tiles = []
    for i in range(0, codes.shape[0], rows_per_tile):
        rows = slice(i, i + rows_per_tile)
        b = None if bias is None else bias[rows].bfloat16()
        tiles.append(
            torch.nn.functional.linear(
                x,
                dequant(
                    codes[rows],
                    first[rows],
                    second[rows] if second is not None else None,
                ),
                b,
            )
        )
    return torch.cat(tiles, dim=-1)


def packed_embedding(
    indices: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """BF16 ``[*indices.shape, K]``: the dequantized rows of the gathered ids."""
    flat = indices.reshape(-1)
    rows = dequant_rows(codes[flat], scale[flat], offset[flat])
    return rows.reshape(*indices.shape, rows.shape[-1])


def fractional_q4_qdq(
    x: torch.Tensor, group_size: int = KV_FQ4_GROUP_SIZE
) -> torch.Tensor:
    """4-bit fractional quantize-dequantize in groups along the last dim.

    Per group: ``scale = fp16(max(span * fp32(1/15), 2^-24))`` with
    ``span = max - min`` (``|max|`` for a constant group),
    ``offset = fp16(min / scale)`` and ``codes = round(x / scale - offset)``
    clamped to ``[0, 15]``. Returns ``(codes + offset) * scale`` in the input
    dtype.
    """
    rows = x.float().unflatten(-1, (x.shape[-1] // group_size, group_size))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2**-24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0, 15)
    return ((codes + offset) * scale).flatten(-2).to(x.dtype)


def inference_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    k_offset: int = 0,
    length: int | None = None,
    group_size: int = FRACTIONAL_GROUP_SIZE,
    split: int = 1,
) -> torch.Tensor:
    """Meta's ``q4_zpf16_a8`` inference numerics as plain torch: the oracle
    for the gfx908 kernels, reproducing their FP32 arithmetic bit for bit
    (each step is exact in float64, then rounded once to FP32).

    ``y[m, n] = a_scale[m] * sum_g scale[n, g] * (dot_g(q[n], a[m]) +
    offset[n, g] * asum_g[m])`` with ``dot_g`` and ``asum_g`` exact integers.
    ``codes`` is uint8 ``[N, K // 2]`` in the canonical layout, ``scale`` and
    ``offset`` FP16 ``[N, K // group_size]`` over the whole row; ``x`` is this
    rank's slice ``[k_offset, k_offset + length)`` of the activation row.
    ``split`` is SPLIT_K: each split's FP32 partial is multiplied by the token
    scale before the ordered sum, as in the kernels and Meta's splitk_reduce.
    """
    m, n = x.shape[0], codes.shape[0]
    length = codes.shape[1] * 2 if length is None else length
    a, a_scale = quantize_per_token_int8(x)  # == int8_act_quant
    a = a.to(torch.float64)
    g0, g1 = k_offset // group_size, (k_offset + length + group_size - 1) // group_size

    def f32(t: torch.Tensor) -> torch.Tensor:
        """One FP32 round-to-nearest of an exactly held value."""
        return t.float().to(torch.float64)

    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    # Meta's split-K: consecutive ranges of cdiv(G, split) whole groups, each
    # accumulated in order, multiplied by the token scale, and the FP32 partials
    # summed in split order.
    ng = g1 - g0
    splits = min(split, ng)
    groups_of = [
        range(
            s * ((ng + splits - 1) // splits),
            min((s + 1) * ((ng + splits - 1) // splits), ng),
        )
        for s in range(splits)
    ]
    rows = 4096  # the float64 codes of a whole lm_head would not fit a card
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        q = (
            unpack_uint4(codes[r0:r1])
            .to(torch.float64)
            .unflatten(-1, (scale.shape[1], group_size))
        )
        s = scale[r0:r1].to(torch.float64)
        o = offset[r0:r1].to(torch.float64)
        total = torch.zeros(m, r1 - r0, dtype=torch.float64, device=x.device)
        for grp in groups_of:
            acc = torch.zeros(m, r1 - r0, dtype=torch.float64, device=x.device)
            for gi in grp:
                g = g0 + gi
                lo, hi = (
                    max(k_offset, g * group_size),
                    min(k_offset + length, (g + 1) * group_size),
                )
                acodes = a[:, lo - k_offset : hi - k_offset]
                # The integer dot and sum are exact here, so every intermediate
                # below is exactly representable in float64 and one FP32 rounding
                # reproduces the kernels' fmaf(offset, asum, dot), fmaf(that,
                # scale, acc) bit for bit.
                dot = acodes @ q[:, g, lo - g * group_size : hi - g * group_size].T
                asum = acodes.sum(-1)
                acc = f32(f32(o[:, g] * asum[:, None] + dot) * s[:, g] + acc)
            # the reduce adds the FP32 partials in split order, in FP32
            total = f32(total + f32(acc * a_scale.to(torch.float64)))
        out[:, r0:r1] = total.bfloat16()
    return out
