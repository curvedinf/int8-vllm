# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Neox RoPE in one Triton kernel, bit for bit the PyTorch-native chain.

This fork runs the rotary embedding through ``RotaryEmbeddingBase.forward_native``:
``cos_sin_cache.index_select(0, positions)``, then ``x1 * cos - x2 * sin`` and
``x2 * cos + x1 * sin`` with every product and every sum rounded to BF16, as
twelve eager kernels a call (about 280 us at a prefill chunk's shape, 14 ms of
one 2048-token chunk of Muse Glimmer 1.5 on an MI100). The HIP custom op does
the same in one kernel with one rounding, which is not the chain's arithmetic.

``rope_neox_bf16_chain`` is the chain in one kernel: the gathers, and each
product and sum rounded to BF16 in the chain's order. It takes the shapes a
causal decoder layer produces (``q`` ``[tokens, heads * head_size]``, ``k``
``[tokens, kv_heads * head_size]``, both BF16 and contiguous; a BF16 contiguous
cache; int64 positions) and returns ``None`` for any other case, so the caller
falls back to the module. Not used while torch.compile traces the model; inside
a captured decode graph it is, where the chain's twelve kernels a layer-call are
launch-bound (the kernel is compiled by the warm-up run that precedes the
capture, as every Triton kernel vLLM captures).
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _rope_neox_kernel(
    q_ptr,
    k_ptr,
    pos_ptr,
    cache_ptr,
    oq_ptr,
    ok_ptr,
    q_stride,
    k_stride,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
):
    t = tl.program_id(0)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    i = tl.arange(0, D // 2)
    cos = tl.load(cache_ptr + pos * D + i).to(tl.float32)
    sin = tl.load(cache_ptr + pos * D + D // 2 + i).to(tl.float32)
    for h in tl.static_range(QH):
        x1 = tl.load(q_ptr + t.to(tl.int64) * q_stride + h * D + i).to(tl.float32)
        x2 = tl.load(q_ptr + t.to(tl.int64) * q_stride + h * D + D // 2 + i).to(
            tl.float32
        )
        # x1 * cos - x2 * sin: each product and the sum rounded to BF16
        o1 = (
            (x1 * cos).to(tl.bfloat16).to(tl.float32)
            - (x2 * sin).to(tl.bfloat16).to(tl.float32)
        ).to(tl.bfloat16)
        o2 = (
            (x2 * cos).to(tl.bfloat16).to(tl.float32)
            + (x1 * sin).to(tl.bfloat16).to(tl.float32)
        ).to(tl.bfloat16)
        tl.store(oq_ptr + t.to(tl.int64) * q_stride + h * D + i, o1)
        tl.store(oq_ptr + t.to(tl.int64) * q_stride + h * D + D // 2 + i, o2)
    for h in tl.static_range(KVH):
        x1 = tl.load(k_ptr + t.to(tl.int64) * k_stride + h * D + i).to(tl.float32)
        x2 = tl.load(k_ptr + t.to(tl.int64) * k_stride + h * D + D // 2 + i).to(
            tl.float32
        )
        o1 = (
            (x1 * cos).to(tl.bfloat16).to(tl.float32)
            - (x2 * sin).to(tl.bfloat16).to(tl.float32)
        ).to(tl.bfloat16)
        o2 = (
            (x2 * cos).to(tl.bfloat16).to(tl.float32)
            + (x1 * sin).to(tl.bfloat16).to(tl.float32)
        ).to(tl.bfloat16)
        tl.store(ok_ptr + t.to(tl.int64) * k_stride + h * D + i, o1)
        tl.store(ok_ptr + t.to(tl.int64) * k_stride + h * D + D // 2 + i, o2)


def rope_neox_bf16_chain(
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    rope,
    num_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``rope(positions, q, k)`` for a Neox-style rotary embedding whose rotary
    dim is the whole head, as one kernel; ``None`` when that is not this call."""
    if (
        torch.compiler.is_compiling()
        or not getattr(rope, "is_neox_style", False)
        or rope.rotary_dim != rope.head_size
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or q.dim() != 2
        or k.dim() != 2
        or not q.is_contiguous()
        or not k.is_contiguous()
        or q.shape[0] == 0
        or q.shape[0] != positions.shape[0]
        or k.shape[0] != positions.shape[0]
        or q.shape[1] != num_heads * rope.head_size
        or k.shape[1] != num_kv_heads * rope.head_size
        or positions.dtype != torch.int64
        or positions.dim() != 1
        or not positions.is_contiguous()
    ):
        return None
    cache = rope._match_cos_sin_cache_dtype(q)
    if cache.dtype != torch.bfloat16 or not cache.is_contiguous():
        return None
    if cache.shape[-1] != rope.head_size:
        return None
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    _rope_neox_kernel[(q.shape[0],)](
        q,
        k,
        positions,
        cache,
        q_out,
        k_out,
        q.stride(0),
        k.stride(0),
        QH=num_heads,
        KVH=num_kv_heads,
        D=rope.head_size,
        num_warps=1,
    )
    return q_out, k_out
