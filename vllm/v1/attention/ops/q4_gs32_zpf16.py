# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``q4_gs32_zpf16``: Meta's ``fractional_q4`` K/V cache.

Muse Glimmer 1.5 quantizes the K and V of its 13 global (NoPE) layers with
``fractional_q4`` in groups of 32 along head_dim, per token and per KV head;
its 39 sliding-window layers stay BF16. For head_size 128 one K (or V) vector
is 64 B of uint4 codes (two per byte, low nibble = even column), four FP16
scales and four FP16 offsets: 80 B.

The quantization is Meta's ``fractional_q4_qdq``
(``examples/models/muse-glimmer/model/model.py`` of pytorch/executorch,
BSD-3-Clause, Meta Platforms): ``scale = fp16(max(span * fp32(1/15), 2^-24))``
with ``span = max - min`` (``|max|`` for a constant group),
``offset = fp16(min / scale)``, ``codes = round(x / scale - offset)`` clamped
to ``[0, 15]``, rounding half to even. The reference caches the dequantized
``(codes + offset) * scale`` in the model dtype; the attention kernel here
rebuilds ``bf16((code + offset) * scale)`` in FP32 before each dot, so it
attends over exactly those values.

Owns the whole mode: the write (quantize + pack) kernel, the read (split-dot
attention) kernel and the ``reshape_and_cache_q4_gs32`` /
``unified_attention_q4_gs32`` entry points.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    cdiv_fn,
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    init_softmax_M,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    _get_tile_size,
    reduce_segments,
)

logger = init_logger(__name__)

GROUP = 32

try:  # Triton >= 3.2
    from triton.language.extra import libdevice as _libdevice
except ImportError:  # older layouts
    from triton.language.math import rint as _rint  # type: ignore
else:
    _rint = _libdevice.rint


def row_bytes(head_size: int) -> int:
    """Bytes per token per KV head for one of K or V."""
    return head_size // 2 + 2 * (2 * (head_size // GROUP))


# ----------------------------------------------------------------------
# Write path: fractional_q4 quantize + pack
# ----------------------------------------------------------------------


@triton.jit
def _quant_store(
    x_ptr,
    codes_ptr,
    scales_ptr,
    offsets_ptr,
    base_codes,
    base_scales,
    base_offsets,
    GROUP: tl.constexpr,
    N_GROUPS: tl.constexpr,
    HALF: tl.constexpr,
):
    """Quantize one head vector with ``fractional_q4_qdq`` and store its
    packed codes, FP16 scales and FP16 offsets."""
    grp = tl.arange(0, N_GROUPS)
    j = tl.arange(0, HALF)
    offs_even = grp[:, None] * GROUP + 2 * j[None, :]
    offs_odd = offs_even + 1
    x_even = tl.load(x_ptr + offs_even).to(tl.float32)
    x_odd = tl.load(x_ptr + offs_odd).to(tl.float32)
    low = tl.minimum(tl.min(x_even, axis=1), tl.min(x_odd, axis=1))
    high = tl.maximum(tl.max(x_even, axis=1), tl.max(x_odd, axis=1))
    span = high - low
    span = tl.where(span > 0, span, tl.abs(high))
    # fp32 clamp, one FP16 rounding, then FP32 arithmetic on the FP16 values.
    scale16 = tl.maximum(span * (1.0 / 15.0), 2**-24).to(tl.float16)
    scale = scale16.to(tl.float32)
    offset16 = (low / scale).to(tl.float16)
    offset = offset16.to(tl.float32)
    # round(x / scale - offset): true division, round half to even.
    q_even = tl.minimum(
        tl.maximum(_rint(x_even / scale[:, None] - offset[:, None]), 0.0), 15.0
    )
    q_odd = tl.minimum(
        tl.maximum(_rint(x_odd / scale[:, None] - offset[:, None]), 0.0), 15.0
    )
    packed = q_even.to(tl.uint8) | (q_odd.to(tl.uint8) << 4)
    tl.store(codes_ptr + base_codes + grp[:, None] * HALF + j[None, :], packed)
    tl.store(scales_ptr + base_scales + grp, scale16)
    tl.store(offsets_ptr + base_offsets + grp, offset16)


@triton.jit
def _reshape_cache_q4_gs32_kernel(
    key_ptr,
    value_ptr,
    k_codes_ptr,
    k_scales_ptr,
    k_offsets_ptr,
    v_codes_ptr,
    v_scales_ptr,
    v_offsets_ptr,
    slot_mapping_ptr,
    stride_key_tok: tl.int64,
    stride_key_head: tl.int64,
    stride_val_tok: tl.int64,
    stride_val_head: tl.int64,
    stride_kc_blk: tl.int64,
    stride_kc_slot: tl.int64,
    stride_kc_head: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_ko_blk: tl.int64,
    stride_ko_slot: tl.int64,
    stride_ko_head: tl.int64,
    stride_vc_blk: tl.int64,
    stride_vc_slot: tl.int64,
    stride_vc_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    stride_vo_blk: tl.int64,
    stride_vo_slot: tl.int64,
    stride_vo_head: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    N_GROUPS: tl.constexpr,
    HALF: tl.constexpr,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    sin = slot % BLOCK_SIZE
    _quant_store(
        key_ptr + tok * stride_key_tok + head * stride_key_head,
        k_codes_ptr,
        k_scales_ptr,
        k_offsets_ptr,
        blk * stride_kc_blk + sin * stride_kc_slot + head * stride_kc_head,
        blk * stride_ks_blk + sin * stride_ks_slot + head * stride_ks_head,
        blk * stride_ko_blk + sin * stride_ko_slot + head * stride_ko_head,
        GROUP,
        N_GROUPS,
        HALF,
    )
    _quant_store(
        value_ptr + tok * stride_val_tok + head * stride_val_head,
        v_codes_ptr,
        v_scales_ptr,
        v_offsets_ptr,
        blk * stride_vc_blk + sin * stride_vc_slot + head * stride_vc_head,
        blk * stride_vs_blk + sin * stride_vs_slot + head * stride_vs_head,
        blk * stride_vo_blk + sin * stride_vo_slot + head * stride_vo_head,
        GROUP,
        N_GROUPS,
        HALF,
    )


def reshape_and_cache_q4_gs32(
    key: torch.Tensor,
    value: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    k_offsets: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    v_offsets: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize K/V with ``fractional_q4`` and write the packed cache."""
    num_tokens, num_kv_heads, head_size = key.shape
    assert head_size == value.shape[2] and head_size % GROUP == 0
    n_groups = head_size // GROUP
    _reshape_cache_q4_gs32_kernel[(num_tokens, num_kv_heads)](
        key,
        value,
        k_codes,
        k_scales,
        k_offsets,
        v_codes,
        v_scales,
        v_offsets,
        slot_mapping,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        k_codes.stride(0),
        k_codes.stride(1),
        k_codes.stride(2),
        k_scales.stride(0),
        k_scales.stride(1),
        k_scales.stride(2),
        k_offsets.stride(0),
        k_offsets.stride(1),
        k_offsets.stride(2),
        v_codes.stride(0),
        v_codes.stride(1),
        v_codes.stride(2),
        v_scales.stride(0),
        v_scales.stride(1),
        v_scales.stride(2),
        v_offsets.stride(0),
        v_offsets.stride(1),
        v_offsets.stride(2),
        BLOCK_SIZE=k_codes.shape[1],
        GROUP=GROUP,
        N_GROUPS=n_groups,
        HALF=GROUP // 2,
        num_warps=4,
        # x / scale must stay a true division and (q + off) * s an add then
        # a multiply: no FMA contraction in the quantizer.
        enable_fp_fusion=False,
    )


# ----------------------------------------------------------------------
# Read path: split-dot attention over the packed cache
# ----------------------------------------------------------------------


@triton.jit
def _dequant_stream(codes, scales, offsets):
    """``bf16((code + offset) * scale)`` in FP32 for one nibble stream."""
    return ((codes.to(tl.float32) + offsets) * scales).to(tl.bfloat16)


@triton.jit
def _attn_q4_gs32_v1(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    k_codes_ptr,
    k_scales_ptr,
    k_offsets_ptr,
    v_codes_ptr,
    v_scales_ptr,
    v_offsets_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    GROUP: tl.constexpr,
    N_GROUPS: tl.constexpr,
    PACKED: tl.constexpr,
    stride_kc_blk: tl.int64,
    stride_kc_slot: tl.int64,
    stride_kc_head: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_ko_blk: tl.int64,
    stride_ko_slot: tl.int64,
    stride_ko_head: tl.int64,
    stride_vc_blk: tl.int64,
    stride_vc_slot: tl.int64,
    stride_vc_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    stride_vo_blk: tl.int64,
    stride_vo_slot: tl.int64,
    stride_vo_head: tl.int64,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0

    offs_m = tl.arange(0, BLOCK_M)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv

    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Split-Q: one stream per nibble. A packed byte holds columns 2j (low)
    # and 2j + 1 (high), which share one group, so each stream carries its own
    # dequantized half of every group.
    offs_p = tl.arange(0, PACKED)
    offs_s0 = offs_p * 2
    offs_s1 = offs_p * 2 + 1
    # Group of packed element j: columns 2j and 2j + 1 lie in group j // 16.
    grp_of_p = offs_p // (GROUP // 2)
    q_base = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
    )
    q_mask = query_mask_0[:, None] & query_mask_1[:, None]
    Q_s0 = tl.load(query_ptr + q_base + offs_s0[None, :], mask=q_mask, other=0.0)
    Q_s1 = tl.load(query_ptr + q_base + offs_s1[None, :], mask=q_mask, other=0.0)

    block_table_offset = seq_idx * block_table_stride

    M = init_softmax_M(
        None, query_offset_1, query_mask_1, segm_idx, BLOCK_M, False, IS_3D
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc_s0 = tl.zeros([BLOCK_M, PACKED], dtype=tl.float32)
    acc_s1 = tl.zeros([BLOCK_M, PACKED], dtype=tl.float32)

    context_len = seq_len - cur_batch_query_len

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len,
        seq_len,
        cur_batch_query_len,
        q_block_local_idx,
        segm_idx,
        tiles_per_segment,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        num_queries_per_kv,
        0,
        False,
        IS_3D,
    )

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)
        slot_in_blk = seq_offset % BLOCK_SIZE

        # K tiles are (PACKED, TILE_SIZE): codes, then the group metadata.
        k_base = (
            physical_block_idx[None, :] * stride_kc_blk
            + slot_in_blk[None, :] * stride_kc_slot
            + kv_head_idx * stride_kc_head
        )
        K_packed = tl.load(
            k_codes_ptr + k_base + offs_p[:, None],
            mask=tile_mask[None, :],
            other=0,
        )
        k_meta = (
            physical_block_idx[None, :] * stride_ks_blk
            + slot_in_blk[None, :] * stride_ks_slot
            + kv_head_idx * stride_ks_head
        )
        k_scales = tl.load(
            k_scales_ptr + k_meta + grp_of_p[:, None],
            mask=tile_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        k_offsets = tl.load(
            k_offsets_ptr
            + physical_block_idx[None, :] * stride_ko_blk
            + slot_in_blk[None, :] * stride_ko_slot
            + kv_head_idx * stride_ko_head
            + grp_of_p[:, None],
            mask=tile_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        K_s0 = _dequant_stream(K_packed & 0xF, k_scales, k_offsets)
        K_s1 = _dequant_stream(K_packed >> 4, k_scales, k_offsets)

        # V tiles are (TILE_SIZE, PACKED).
        v_base = (
            physical_block_idx[:, None] * stride_vc_blk
            + slot_in_blk[:, None] * stride_vc_slot
            + kv_head_idx * stride_vc_head
        )
        V_packed = tl.load(
            v_codes_ptr + v_base + offs_p[None, :],
            mask=tile_mask[:, None],
            other=0,
        )
        v_meta = (
            physical_block_idx[:, None] * stride_vs_blk
            + slot_in_blk[:, None] * stride_vs_slot
            + kv_head_idx * stride_vs_head
        )
        v_scales = tl.load(
            v_scales_ptr + v_meta + grp_of_p[None, :],
            mask=tile_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v_offsets = tl.load(
            v_offsets_ptr
            + physical_block_idx[:, None] * stride_vo_blk
            + slot_in_blk[:, None] * stride_vo_slot
            + kv_head_idx * stride_vo_head
            + grp_of_p[None, :],
            mask=tile_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        V_s0 = _dequant_stream(V_packed & 0xF, v_scales, v_offsets)
        V_s1 = _dequant_stream(V_packed >> 4, v_scales, v_offsets)

        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_kv_seq_mask(
            query_abs_pos,
            seq_offset,
            seq_idx,
            seq_len,
            None,
            0,
            False,
            0,
        )

        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        S += scale * (tl.dot(Q_s0, K_s0) + tl.dot(Q_s1, K_s1))
        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        M, L, P, alpha = softmax_step(S, M, L)
        acc_s0 = acc_s0 * alpha[:, None]
        acc_s1 = acc_s1 * alpha[:, None]
        P_bf16 = P.to(tl.bfloat16)
        acc_s0 += tl.dot(P_bf16, V_s0)
        acc_s1 += tl.dot(P_bf16, V_s1)

    out_mask = query_mask_0[:, None] & query_mask_1[:, None]
    if IS_3D:
        segm_base = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + segm_idx * HEAD_SIZE_PADDED
        )
        tl.store(
            segm_output_ptr + segm_base + offs_s0[None, :],
            acc_s0,
            mask=out_mask,
        )
        tl.store(
            segm_output_ptr + segm_base + offs_s1[None, :],
            acc_s1,
            mask=out_mask,
        )
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            query_offset_0,
            query_offset_1,
            segm_idx,
            M,
            L,
            query_mask_0,
            query_mask_1,
            num_query_heads,
            NUM_SEGMENTS_PER_SEQ,
        )
    else:
        acc_s0 = acc_s0 / L[:, None]
        acc_s1 = acc_s1 / L[:, None]
        out_base = (
            query_offset_0[:, None] * output_stride_0
            + query_offset_1[:, None] * output_stride_1
        )
        tl.store(output_ptr + out_base + offs_s0[None, :], acc_s0, mask=out_mask)
        tl.store(output_ptr + out_base + offs_s1[None, :], acc_s1, mask=out_mask)


# ----------------------------------------------------------------------
# Read path 2: the same attention with tile-shaped loads. The first kernel
# executes ~2,000 instructions per wavefront per 32-token tile, 40 of them
# MFMA: issue-bound in address math, masked loads and layout conversions.
# This one keeps the arithmetic (bit for bit at TILE 32 up to the order of the
# softmax normalizer's sum) and changes how the tile is fed:
#  - the 64 B of codes of a token are loaded as one row ([TILE, PACKED], the
#    cache's own order); the dot takes the transpose;
#  - the four per-token group values of scale and offset are loaded as a
#    [TILE, 4] tile and broadcast, not gathered four times into [TILE, PACKED];
#  - bf16((c + o) * s) as fma(c, s, o * s): c * s and o * s are exact in FP32
#    and both forms round the same exact product once;
#  - a full tile loads unmasked, and a tile that ends before the block's first
#    query position takes no causal mask (every earlier tile is fully visible).
# At TILE 32 and 4 warps: 3.2 ms against 4.2 for 32 x 1 rows at 44k, 6.5
# against 8.5 for 32 x 4 rows, 28 against 36 ms for a 2048-token chunk at 40k;
# at TILE 64: 2.7, 5.6 and 24 ms.
# ----------------------------------------------------------------------


@triton.jit
def _dq_bf16(c, s, os_):
    """``bf16((c + o) * s)`` from ``c``, ``s`` and ``o * s``."""
    return tl.fma(c.to(tl.float32), s, os_).to(tl.bfloat16)


@triton.jit
def _group_loads(ptr, tok, mask, full: tl.constexpr, grp4):
    """The four per-token group values as a [TILE, 4] tile."""
    if full:
        return tl.load(ptr + tok[:, None] + grp4[None, :])
    else:
        return tl.load(
            ptr + tok[:, None] + grp4[None, :], mask=mask[:, None], other=0.0
        )


@triton.jit
def _q4_tile(
    j,
    full: tl.constexpr,
    safe: tl.constexpr,
    acc_s0,
    acc_s1,
    M,
    L,
    Q_s0,
    Q_s1,
    query_pos,
    query_mask_0,
    query_mask_1,
    context_len,
    seq_idx,
    seq_len,
    max_seq_prefix_len,
    scale,
    k_codes_ptr,
    k_scales_ptr,
    k_offsets_ptr,
    v_codes_ptr,
    v_scales_ptr,
    v_offsets_ptr,
    block_tables_ptr,
    block_table_offset,
    kv_head_idx,
    stride_kc_blk,
    stride_kc_slot,
    stride_kc_head,
    stride_ks_blk,
    stride_ks_slot,
    stride_ks_head,
    stride_ko_blk,
    stride_ko_slot,
    stride_ko_head,
    stride_vc_blk,
    stride_vc_slot,
    stride_vc_head,
    stride_vs_blk,
    stride_vs_slot,
    stride_vs_head,
    stride_vo_blk,
    stride_vo_slot,
    stride_vo_head,
    TILE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    PACKED: tl.constexpr,
):
    offs_t = tl.arange(0, TILE_SIZE)
    offs_p = tl.arange(0, PACKED)
    grp4 = tl.arange(0, 4)
    seq_offset = j * TILE_SIZE + offs_t
    tile_mask = seq_offset < max_seq_prefix_len
    physical_block_idx = tl.load(
        block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
    ).to(tl.int64)
    slot_in_blk = seq_offset % BLOCK_SIZE

    # K: token-major tiles [TILE_SIZE, PACKED]; the dot takes the transpose.
    k_tok = physical_block_idx * stride_kc_blk + slot_in_blk * stride_kc_slot
    ks_tok = physical_block_idx * stride_ks_blk + slot_in_blk * stride_ks_slot
    ko_tok = physical_block_idx * stride_ko_blk + slot_in_blk * stride_ko_slot
    if full:
        K_packed = tl.load(
            k_codes_ptr
            + kv_head_idx * stride_kc_head
            + k_tok[:, None]
            + offs_p[None, :]
        )
    else:
        K_packed = tl.load(
            k_codes_ptr
            + kv_head_idx * stride_kc_head
            + k_tok[:, None]
            + offs_p[None, :],
            mask=tile_mask[:, None],
            other=0,
        )
    ks4 = _group_loads(
        k_scales_ptr + kv_head_idx * stride_ks_head, ks_tok, tile_mask, full, grp4
    ).to(tl.float32)
    ko4 = _group_loads(
        k_offsets_ptr + kv_head_idx * stride_ko_head, ko_tok, tile_mask, full, grp4
    ).to(tl.float32)
    k_scales = tl.reshape(
        tl.broadcast_to(ks4[:, :, None], (TILE_SIZE, 4, GROUP // 2)),
        (TILE_SIZE, PACKED),
    )
    k_os = tl.reshape(
        tl.broadcast_to((ko4 * ks4)[:, :, None], (TILE_SIZE, 4, GROUP // 2)),
        (TILE_SIZE, PACKED),
    )
    K_s0 = _dq_bf16(K_packed & 0xF, k_scales, k_os)
    K_s1 = _dq_bf16(K_packed >> 4, k_scales, k_os)

    v_tok = physical_block_idx * stride_vc_blk + slot_in_blk * stride_vc_slot
    vs_tok = physical_block_idx * stride_vs_blk + slot_in_blk * stride_vs_slot
    vo_tok = physical_block_idx * stride_vo_blk + slot_in_blk * stride_vo_slot
    if full:
        V_packed = tl.load(
            v_codes_ptr
            + kv_head_idx * stride_vc_head
            + v_tok[:, None]
            + offs_p[None, :]
        )
    else:
        V_packed = tl.load(
            v_codes_ptr
            + kv_head_idx * stride_vc_head
            + v_tok[:, None]
            + offs_p[None, :],
            mask=tile_mask[:, None],
            other=0,
        )
    vs4 = _group_loads(
        v_scales_ptr + kv_head_idx * stride_vs_head, vs_tok, tile_mask, full, grp4
    ).to(tl.float32)
    vo4 = _group_loads(
        v_offsets_ptr + kv_head_idx * stride_vo_head, vo_tok, tile_mask, full, grp4
    ).to(tl.float32)
    v_scales = tl.reshape(
        tl.broadcast_to(vs4[:, :, None], (TILE_SIZE, 4, GROUP // 2)),
        (TILE_SIZE, PACKED),
    )
    v_os = tl.reshape(
        tl.broadcast_to((vo4 * vs4)[:, :, None], (TILE_SIZE, 4, GROUP // 2)),
        (TILE_SIZE, PACKED),
    )
    V_s0 = _dq_bf16(V_packed & 0xF, v_scales, v_os)
    V_s1 = _dq_bf16(V_packed >> 4, v_scales, v_os)

    S = scale * (tl.dot(Q_s0, tl.trans(K_s0)) + tl.dot(Q_s1, tl.trans(K_s1)))
    if not safe:
        # Only a tile that reaches the block's first query position needs the
        # causal mask; every earlier tile is fully visible to all its rows.
        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_kv_seq_mask(
            query_abs_pos, seq_offset, seq_idx, seq_len, None, 0, False, 0
        )
        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )
    M, L, P, alpha = softmax_step(S, M, L)
    acc_s0 = acc_s0 * alpha[:, None]
    acc_s1 = acc_s1 * alpha[:, None]
    P_bf16 = P.to(tl.bfloat16)
    acc_s0 += tl.dot(P_bf16, V_s0)
    acc_s1 += tl.dot(P_bf16, V_s1)
    return acc_s0, acc_s1, M, L


@triton.jit
def _attn_q4_gs32_tiled(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    k_codes_ptr,
    k_scales_ptr,
    k_offsets_ptr,
    v_codes_ptr,
    v_scales_ptr,
    v_offsets_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    GROUP: tl.constexpr,
    N_GROUPS: tl.constexpr,
    PACKED: tl.constexpr,
    stride_kc_blk: tl.int64,
    stride_kc_slot: tl.int64,
    stride_kc_head: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_ko_blk: tl.int64,
    stride_ko_slot: tl.int64,
    stride_ko_head: tl.int64,
    stride_vc_blk: tl.int64,
    stride_vc_slot: tl.int64,
    stride_vc_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    stride_vo_blk: tl.int64,
    stride_vo_slot: tl.int64,
    stride_vo_head: tl.int64,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )
    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return
    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0

    offs_m = tl.arange(0, BLOCK_M)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)
    q_mask = query_mask_0[:, None] & query_mask_1[:, None]

    # Split-Q: one stream per nibble. Packed byte j holds columns 2j (low)
    # and 2j + 1 (high) of one group, j // 16.
    offs_p = tl.arange(0, PACKED)
    q_base = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
    )
    Q_s0 = tl.load(query_ptr + q_base + 2 * offs_p[None, :], mask=q_mask, other=0.0)
    Q_s1 = tl.load(query_ptr + q_base + 2 * offs_p[None, :] + 1, mask=q_mask, other=0.0)

    block_table_offset = seq_idx * block_table_stride
    M = init_softmax_M(
        None, query_offset_1, query_mask_1, segm_idx, BLOCK_M, False, IS_3D
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc_s0 = tl.zeros([BLOCK_M, PACKED], dtype=tl.float32)
    acc_s1 = tl.zeros([BLOCK_M, PACKED], dtype=tl.float32)
    context_len = seq_len - cur_batch_query_len

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len,
        seq_len,
        cur_batch_query_len,
        q_block_local_idx,
        segm_idx,
        tiles_per_segment,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        num_queries_per_kv,
        0,
        False,
        IS_3D,
    )

    # Full tiles load unmasked: no per-element predicates or selects. Only a
    # partial last tile of the segment (its end past the bound) keeps the mask.
    full_hi = loop_hi
    if (loop_hi - 1) * TILE_SIZE + TILE_SIZE > max_seq_prefix_len:
        full_hi = loop_hi - 1
    # Tiles that end before the block's first query position are fully
    # visible to every row: no causal mask.
    first_pos = context_len + q_block_local_idx * BLOCK_Q
    safe_hi = tl.minimum((first_pos + 1) // TILE_SIZE, full_hi)
    for j in range(loop_lo, safe_hi):
        acc_s0, acc_s1, M, L = _q4_tile(
            j,
            True,
            True,
            acc_s0,
            acc_s1,
            M,
            L,
            Q_s0,
            Q_s1,
            query_pos,
            query_mask_0,
            query_mask_1,
            context_len,
            seq_idx,
            seq_len,
            max_seq_prefix_len,
            scale,
            k_codes_ptr,
            k_scales_ptr,
            k_offsets_ptr,
            v_codes_ptr,
            v_scales_ptr,
            v_offsets_ptr,
            block_tables_ptr,
            block_table_offset,
            kv_head_idx,
            stride_kc_blk,
            stride_kc_slot,
            stride_kc_head,
            stride_ks_blk,
            stride_ks_slot,
            stride_ks_head,
            stride_ko_blk,
            stride_ko_slot,
            stride_ko_head,
            stride_vc_blk,
            stride_vc_slot,
            stride_vc_head,
            stride_vs_blk,
            stride_vs_slot,
            stride_vs_head,
            stride_vo_blk,
            stride_vo_slot,
            stride_vo_head,
            TILE_SIZE=TILE_SIZE,
            BLOCK_SIZE=BLOCK_SIZE,
            GROUP=GROUP,
            PACKED=PACKED,
        )
    for j in range(safe_hi, full_hi):
        acc_s0, acc_s1, M, L = _q4_tile(
            j,
            True,
            False,
            acc_s0,
            acc_s1,
            M,
            L,
            Q_s0,
            Q_s1,
            query_pos,
            query_mask_0,
            query_mask_1,
            context_len,
            seq_idx,
            seq_len,
            max_seq_prefix_len,
            scale,
            k_codes_ptr,
            k_scales_ptr,
            k_offsets_ptr,
            v_codes_ptr,
            v_scales_ptr,
            v_offsets_ptr,
            block_tables_ptr,
            block_table_offset,
            kv_head_idx,
            stride_kc_blk,
            stride_kc_slot,
            stride_kc_head,
            stride_ks_blk,
            stride_ks_slot,
            stride_ks_head,
            stride_ko_blk,
            stride_ko_slot,
            stride_ko_head,
            stride_vc_blk,
            stride_vc_slot,
            stride_vc_head,
            stride_vs_blk,
            stride_vs_slot,
            stride_vs_head,
            stride_vo_blk,
            stride_vo_slot,
            stride_vo_head,
            TILE_SIZE=TILE_SIZE,
            BLOCK_SIZE=BLOCK_SIZE,
            GROUP=GROUP,
            PACKED=PACKED,
        )
    if full_hi != loop_hi:
        acc_s0, acc_s1, M, L = _q4_tile(
            loop_hi - 1,
            False,
            False,
            acc_s0,
            acc_s1,
            M,
            L,
            Q_s0,
            Q_s1,
            query_pos,
            query_mask_0,
            query_mask_1,
            context_len,
            seq_idx,
            seq_len,
            max_seq_prefix_len,
            scale,
            k_codes_ptr,
            k_scales_ptr,
            k_offsets_ptr,
            v_codes_ptr,
            v_scales_ptr,
            v_offsets_ptr,
            block_tables_ptr,
            block_table_offset,
            kv_head_idx,
            stride_kc_blk,
            stride_kc_slot,
            stride_kc_head,
            stride_ks_blk,
            stride_ks_slot,
            stride_ks_head,
            stride_ko_blk,
            stride_ko_slot,
            stride_ko_head,
            stride_vc_blk,
            stride_vc_slot,
            stride_vc_head,
            stride_vs_blk,
            stride_vs_slot,
            stride_vs_head,
            stride_vo_blk,
            stride_vo_slot,
            stride_vo_head,
            TILE_SIZE=TILE_SIZE,
            BLOCK_SIZE=BLOCK_SIZE,
            GROUP=GROUP,
            PACKED=PACKED,
        )
    out_mask = query_mask_0[:, None] & query_mask_1[:, None]
    if IS_3D:
        segm_base = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + segm_idx * HEAD_SIZE_PADDED
        )
        tl.store(
            segm_output_ptr + segm_base + 2 * offs_p[None, :], acc_s0, mask=out_mask
        )
        tl.store(
            segm_output_ptr + segm_base + 2 * offs_p[None, :] + 1, acc_s1, mask=out_mask
        )
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            query_offset_0,
            query_offset_1,
            segm_idx,
            M,
            L,
            query_mask_0,
            query_mask_1,
            num_query_heads,
            NUM_SEGMENTS_PER_SEQ,
        )
    else:
        acc_s0 = acc_s0 / L[:, None]
        acc_s1 = acc_s1 / L[:, None]
        out_base = (
            query_offset_0[:, None] * output_stride_0
            + query_offset_1[:, None] * output_stride_1
        )
        tl.store(output_ptr + out_base + 2 * offs_p[None, :], acc_s0, mask=out_mask)
        tl.store(output_ptr + out_base + 2 * offs_p[None, :] + 1, acc_s1, mask=out_mask)


_KERNELS = {"tiled": _attn_q4_gs32_tiled, "v1": _attn_q4_gs32_v1}

# segment buffers of the FlyDSL prefill kernel, grown as batches need them
_PREFILL_SEGM = {}
_PREFILL_ROWS = 64  # query rows a block (eight tokens at GQA 8)
# _PREFILL_SEGMENTS: the K/V segments of every prefill-shaped q4 batch, one count at
# every batch size and context. The count was chosen from the batch's query blocks (8
# segments up to 512 rows, 4 at 1024-2047, 2 at 2048; none under 4k tokens), and
# segments are a summation order: the same query rows came out differently alone (a
# prefix-cache tail: 79 tokens, 8 segments) from inside a 2048-token chunk (2 segments)
# by up to 1.4 BF16 units, which moved every later token of a cached prompt. A fixed
# count costs nothing: against the old rule, 8 segments is faster at 2048 rows (8686 ->
# 8371 us at 22k, 46.5 -> 44.2 ms at 110k, 93.7 -> 88.3 at 198k) and the same at 512,
# 79 and 9 rows. Chunks of 9-64 tokens took the Triton kernel before (1.4 units from
# this one); they take this one now, so a prompt's rows read the same whatever the
# chunk they fall in. Decode-shaped rows (up to 8 tokens a sequence) keep the decode
# path in mixed batches too (rocm_aiter_unified_attn splits those batches by query
# length).
_PREFILL_SEGMENTS = 8
# VLLM_Q4_DECODE_PREFILL=1 (on the FlyDSL decode path's switch VLLM_Q4_ATTN_FLYDSL=1;
# the glimmer15 launcher's default): a decode-shaped batch (up to 8 query tokens a
# sequence) of at most _DECODE_PREFILL_ROWS query rows runs the FlyDSL prefill kernel
# instead of the decode kernel, with a fixed _DECODE_PREFILL_SEGMENTS segments. A
# captured graph bakes one launch a batch size, so the count cannot follow the context;
# it does not follow the batch either: a sequence's output is the same whatever else
# runs beside it, as with the decode kernel's fixed 64 splits. The decode kernel does
# its Q.K^T and P.V in 16-row MFMA chains; the prefill kernel, a 64-row block over full
# tiles, takes 37-46% less a layer-call at 110k-198k tokens at every batch size (a
# replayed graph, us at 198k: C1 1057 -> 650, C2 1812 -> 1080, C4 3386 -> 2055-2103, C8
# 6624 -> 4000, C32 26163 -> 16295) and less at 22k too once the K/V is cold as in a
# served step (a 96 MB copy between calls: C1 209 -> 128, C2 314 -> 214, C4 534 -> 385).
# Below about 4k tokens it costs instead, most where many segments sit empty: at 300
# tokens C1 20 -> 32 us, C2 23 -> 51, C4 32 -> 97, C8 54 -> 187, C32 305 -> 831. The
# segment buffer (134 MB at 256 rows: every sequence of eight tokens the launcher
# admits) is reserved at the backend's construction so the captured graphs bake the
# route. Another summation order: against a float64 oracle each kernel is 0.9-1.0 BF16
# units of the output's largest value from it, and they are 0.5-1.7 units apart. Decode
# on the same K/V is bit for bit reproducible (two cached runs of a long prompt: max |d|
# 0.000), as with the decode kernel.

_DECODE_PREFILL_ROWS = 256  # query rows: 32 sequences of eight tokens (C32 at NS=7)
_DECODE_PREFILL_SEGMENTS = 128  # K/V segments a sequence, at every batch size


def _decode_prefill_route() -> bool:
    """The decode-shaped route's switch: ``VLLM_Q4_DECODE_PREFILL=1``, on the FlyDSL
    decode path's own switch (``VLLM_Q4_ATTN_FLYDSL=1``)."""
    return (
        os.environ.get("VLLM_Q4_ATTN_FLYDSL", "0") == "1"
        and os.environ.get("VLLM_Q4_DECODE_PREFILL", "0") == "1"
    )


def _q4_prefill_segments(device, rows, heads, nseg):
    """The three segment buffers: ``rows`` query tokens, ``nseg`` segments each."""
    key = (str(device), heads, nseg)
    have = _PREFILL_SEGM.get(key)
    if have is None or have[0].shape[0] < rows:
        import torch

        have = (
            torch.empty(
                (rows, heads, nseg, GROUP * 4), dtype=torch.float32, device=device
            ),
            torch.empty((rows, heads, nseg), dtype=torch.float32, device=device),
            torch.empty((rows, heads, nseg), dtype=torch.float32, device=device),
        )
        _PREFILL_SEGM[key] = have
    return have[0][:rows], have[1][:rows], have[2][:rows]


def reserve_decode_prefill_segments(
    device, num_query_heads: int, num_kv_heads: int
) -> None:
    """Allocate the decode-shaped route's segment buffer (every launch of up to
    ``_DECODE_PREFILL_ROWS`` query rows shares it) before any graph is captured: a
    capture without the buffer would keep the decode kernel."""
    if not _decode_prefill_route():
        return
    if num_query_heads // num_kv_heads not in (2, 4, 8, 16):
        return
    _q4_prefill_segments(
        device, _DECODE_PREFILL_ROWS, num_query_heads, _DECODE_PREFILL_SEGMENTS
    )


def _q4_prefill_flydsl(
    q,
    k_codes,
    k_scales,
    k_offsets,
    v_codes,
    v_scales,
    v_offsets,
    out,
    *,
    cu_seqlens_q,
    seqused_k,
    softmax_scale,
    block_table,
    head_size,
    block_size,
    num_queries_per_kv,
    segments=None,
):
    """The FlyDSL prefill kernel for this call, or False on a shape it does not take:
    ``_PREFILL_SEGMENTS`` K/V segments a sequence (``segments`` overrides them: the
    decode-shaped route), ``reduce_segments`` combining them.  The buffers are
    allocated outside graph capture: a capture without them keeps the Triton kernel."""
    if os.environ.get("VLLM_Q4_PREFILL_FLYDSL", "1") != "1":
        return False
    if head_size != 128 or block_size != 128 or num_queries_per_kv not in (2, 4, 8, 16):
        return False
    num_seqs = len(seqused_k)
    block_q = _PREFILL_ROWS // num_queries_per_kv
    nseg = _PREFILL_SEGMENTS if segments is None else segments
    import torch

    heads = q.shape[1]
    key = (str(q.device), heads, nseg)
    capturing = q.device.type != "cuda" or torch.cuda.is_current_stream_capturing()
    if (
        nseg > 1
        and capturing
        and (key not in _PREFILL_SEGM or _PREFILL_SEGM[key][0].shape[0] < q.shape[0])
    ):
        return False
    from aiter.ops.flydsl.kernels.gfx908_q4_gs32_prefill import q4_attn_prefill

    kw = {}
    if nseg > 1:
        kw = dict(
            zip(
                ("segm_output", "segm_max", "segm_expsum"),
                _q4_prefill_segments(q.device, q.shape[0], heads, nseg),
            )
        )
    try:
        q4_attn_prefill(
            q,
            k_codes,
            k_scales,
            k_offsets,
            v_codes,
            v_scales,
            v_offsets,
            block_table,
            cu_seqlens_q,
            seqused_k,
            out,
            softmax_scale,
            rg=_PREFILL_ROWS // 64,
            # a prefill chunk's blocks sit on the absolute grid over the token
            # positions; a decode step's eight rows are one block of their own
            align=0 if segments is not None else 1,
            **kw,
        )
    except (ImportError, ValueError, RuntimeError):
        logger.exception(
            "VLLM_Q4_PREFILL_FLYDSL: the FlyDSL prefill kernel did not take the call"
        )
        return False
    if nseg > 1:
        reduce_segments[(q.shape[0], heads)](
            output_ptr=out,
            segm_output_ptr=kw["segm_output"],
            segm_max_ptr=kw["segm_max"],
            segm_expsum_ptr=kw["segm_expsum"],
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=heads,
            out_scale_inv=1.0,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=GROUP,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=block_q,
            NUM_SEGMENTS_PER_SEQ=nseg,
            USE_FP8=False,
            PER_BLOCK=1 if segments is not None else 2,
        )
    return True


def unified_attention_q4_gs32(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    k_offsets: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    v_offsets: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    seqused_k: torch.Tensor,
    softmax_scale: float,
    block_table: torch.Tensor,
    seq_threshold_3D: int | None = None,
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
) -> None:
    """Causal paged attention over the ``q4_gs32_zpf16`` cache, into *out*.

    With the split-KV buffers supplied, decode-shaped batches (short queries,
    many sequences) run one segment per program and ``reduce_segments``
    combines them.  ``max_seqlen_k``, the longest sequence as a host int,
    spares the prefill kernel's segment count a device read.
    """
    import vllm.envs as envs

    block_size = v_codes.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = v_codes.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size = q.shape[2]
    packed = head_size // 2
    assert head_size % GROUP == 0 and k_codes.shape[-1] == packed

    BLOCK_M = (
        16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
    )
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    # Rows per program. The generic 16 rows are 2 queries at GQA 8:1, and
    # every K/V tile is fetched and dequantized once per program: quadratic
    # in a prefill chunk's context (107 ms per layer-call for one 2048-token
    # chunk at 40k). Real prefill chunks take the gfx908 levers of
    # ``triton_unified_attention`` (``VLLM_UA_PREFILL_BLOCKM`` / ``_WARPS``;
    # 128 rows with 4 warps is 3.3x faster at every context); a verify batch
    # (q_len = draft + 1) is decode-shaped and keeps its own lever, off by
    # default (128 rows is 1.5x at 40k but slower for a single stream).
    num_warps = 4
    if max_seqlen_q > 64:
        if blockm := os.environ.get("VLLM_UA_PREFILL_BLOCKM"):
            BLOCK_M = max(16, int(blockm))
            BLOCK_Q = BLOCK_M // num_queries_per_kv
        num_warps = int(os.environ.get("VLLM_UA_PREFILL_WARPS", "4"))
    elif max_seqlen_q > 1:
        if blockm := os.environ.get("VLLM_Q4_VERIFY_BLOCKM"):
            BLOCK_M = max(16, int(blockm))
            BLOCK_Q = BLOCK_M // num_queries_per_kv
            num_warps = 8 if BLOCK_M > 16 else 4
    # ``_attn_q4_gs32_tiled`` (the default) runs 4 warps at every shape.
    # TILE 32 leaves its outputs within one BF16 unit of the first kernel's;
    # TILE 64 is another 13-15% faster but the online softmax then rescales
    # at other points, which moves attention outputs by up to 3e-3 of the
    # largest one (``VLLM_Q4_ATTN_TILE=64`` opts in).
    # ``VLLM_Q4_ATTN_KERNEL=v1`` keeps the first kernel with the generic tile
    # (A/B runs).
    kernel = _KERNELS.get(
        os.environ.get("VLLM_Q4_ATTN_KERNEL", "tiled"), _KERNELS["tiled"]
    )
    if kernel is _attn_q4_gs32_tiled:
        num_warps = 4
        tile = int(os.environ.get("VLLM_Q4_ATTN_TILE", "32"))
        tile_prefill = tile_decode = tile
    else:
        tile_prefill = _get_tile_size(head_size, 0, q.element_size(), is_prefill=True)
        tile_decode = _get_tile_size(head_size, 0, q.element_size(), is_prefill=False)
    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs

    use_3d = not (
        seq_threshold_3D is None
        or num_par_softmax_segments is None
        or softmax_segm_output is None
        or softmax_segm_max is None
        or softmax_segm_expsum is None
        or max_seqlen_q > 8
        or num_seqs > seq_threshold_3D
        or q.shape[0] > softmax_segm_output.shape[0]
        or envs.VLLM_BATCH_INVARIANT
    )
    segm_output_ptr = softmax_segm_output if use_3d else out
    segm_max_ptr = softmax_segm_max if use_3d else out
    segm_expsum_ptr = softmax_segm_expsum if use_3d else out
    num_segments = num_par_softmax_segments if use_3d else 1
    if use_3d:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = tile_decode
    else:
        grid = (total_num_q_blocks, num_kv_heads)
        tile_size = tile_prefill

    # ``VLLM_Q4_ATTN_FLYDSL=1``: the split-KV path through the FlyDSL port of
    # ``_attn_q4_gs32_tiled`` (aiter ``gfx908_q4_gs32_attn``), bit for bit with
    # it on the exactness harness and ~2x at long context: 16 rows a program,
    # one token and 32-dim group a thread, Q.K^T interleaved with the softmax.
    # The port takes a 128-dim head, page 128 and a power-of-two query heads per
    # K/V head dividing its 16 rows; query lengths may be ragged (each sequence
    # keeps the Triton kernel's block mapping).  Any other shape keeps Triton.
    flydsl = use_3d and os.environ.get("VLLM_Q4_ATTN_FLYDSL", "0") == "1"
    if flydsl and not (
        head_size == 128
        and block_size == 128
        and num_queries_per_kv in (1, 2, 4, 8, 16)
    ):
        if not getattr(unified_attention_q4_gs32, "_flydsl_skipped", False):
            unified_attention_q4_gs32._flydsl_skipped = True
            logger.info(
                "VLLM_Q4_ATTN_FLYDSL: shape not taken by the FlyDSL port, using "
                "Triton: %d tokens, %d query heads, %d K/V heads, max query len %d, "
                "head %d, page %d, %d sequences",
                q.shape[0],
                num_query_heads,
                num_kv_heads,
                max_seqlen_q,
                head_size,
                block_size,
                num_seqs,
            )
        flydsl = False
    # a prefill-shaped batch (a chunk of query tokens a sequence, whatever its size):
    # the FlyDSL prefill kernel, 64 query rows a block over full MFMA tiles, its K/V
    # range in _PREFILL_SEGMENTS segments at every batch size
    # (VLLM_Q4_PREFILL_FLYDSL=0: Triton)
    if not use_3d and _q4_prefill_flydsl(
        q,
        k_codes,
        k_scales,
        k_offsets,
        v_codes,
        v_scales,
        v_offsets,
        out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        block_table=block_table,
        head_size=head_size,
        block_size=block_size,
        num_queries_per_kv=num_queries_per_kv,
    ):
        return
    # a decode-shaped batch (VLLM_Q4_DECODE_PREFILL): the prefill kernel, fixed segments
    if (
        use_3d
        and _decode_prefill_route()
        and max_seqlen_k is not None
        and q.shape[0] <= _DECODE_PREFILL_ROWS
        and num_queries_per_kv in (2, 4, 8, 16)
    ):
        segments = _DECODE_PREFILL_SEGMENTS
        if _q4_prefill_flydsl(
            q,
            k_codes,
            k_scales,
            k_offsets,
            v_codes,
            v_scales,
            v_offsets,
            out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            block_table=block_table,
            head_size=head_size,
            block_size=block_size,
            num_queries_per_kv=num_queries_per_kv,
            segments=segments,
        ):
            if not getattr(unified_attention_q4_gs32, "_decode_prefill_logged", False):
                unified_attention_q4_gs32._decode_prefill_logged = True
                logger.info(
                    "VLLM_Q4_DECODE_PREFILL: decode-shaped attention (%d query rows) "
                    "takes the FlyDSL prefill kernel with %d segments",
                    q.shape[0],
                    segments,
                )
            return
    if flydsl:
        from aiter.ops.flydsl.kernels.gfx908_q4_gs32_attn import q4_attn_segments

        q4_attn_segments(
            q,
            k_codes,
            k_scales,
            k_offsets,
            v_codes,
            v_scales,
            v_offsets,
            block_table,
            cu_seqlens_q,
            seqused_k,
            softmax_segm_output,
            softmax_segm_max,
            softmax_segm_expsum,
            softmax_scale,
        )
    else:
        kernel[grid](
            output_ptr=out,
            segm_output_ptr=segm_output_ptr,
            segm_max_ptr=segm_max_ptr,
            segm_expsum_ptr=segm_expsum_ptr,
            query_ptr=q,
            k_codes_ptr=k_codes,
            k_scales_ptr=k_scales,
            k_offsets_ptr=k_offsets,
            v_codes_ptr=v_codes,
            v_scales_ptr=v_scales,
            v_offsets_ptr=v_offsets,
            block_tables_ptr=block_table,
            seq_lens_ptr=seqused_k,
            scale=softmax_scale,
            num_query_heads=num_query_heads,
            num_queries_per_kv=num_queries_per_kv,
            block_table_stride=block_table.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            BLOCK_SIZE=block_size,
            TILE_SIZE=tile_size,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            GROUP=GROUP,
            N_GROUPS=head_size // GROUP,
            PACKED=packed,
            stride_kc_blk=k_codes.stride(0),
            stride_kc_slot=k_codes.stride(1),
            stride_kc_head=k_codes.stride(2),
            stride_ks_blk=k_scales.stride(0),
            stride_ks_slot=k_scales.stride(1),
            stride_ks_head=k_scales.stride(2),
            stride_ko_blk=k_offsets.stride(0),
            stride_ko_slot=k_offsets.stride(1),
            stride_ko_head=k_offsets.stride(2),
            stride_vc_blk=v_codes.stride(0),
            stride_vc_slot=v_codes.stride(1),
            stride_vc_head=v_codes.stride(2),
            stride_vs_blk=v_scales.stride(0),
            stride_vs_slot=v_scales.stride(1),
            stride_vs_head=v_scales.stride(2),
            stride_vo_blk=v_offsets.stride(0),
            stride_vo_slot=v_offsets.stride(1),
            stride_vo_head=v_offsets.stride(2),
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            num_seqs=num_seqs,
            BLOCK_M=BLOCK_M,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            IS_3D=use_3d,
            num_warps=num_warps,
            num_stages=1,
        )

    if use_3d:
        reduce_segments[(q.shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            out_scale_inv=1.0,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=tile_decode,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_par_softmax_segments,
            USE_FP8=False,
        )


def cache_views(kv_cache: torch.Tensor, head_size: int):
    """Split a ``(num_blocks, num_kv_heads, block_size, 2 * row_bytes)``
    uint8 cache into six per-half views, each
    ``(num_blocks, block_size, num_kv_heads, width)``:
    ``(k_codes, k_scales, k_offsets, v_codes, v_scales, v_offsets)``.

    Content per (head, slot), in FP16 units: ``K codes | K scales |
    K offsets | V codes | V scales | V offsets``.
    """
    row = row_bytes(head_size)
    assert kv_cache.shape[-1] == 2 * row and kv_cache.dtype == torch.uint8
    code_units = head_size // 4  # two codes per byte
    meta_units = head_size // GROUP  # one FP16 scale or offset per group
    f16 = kv_cache.view(torch.float16).transpose(1, 2)
    views = []
    for base in (0, head_size // 4 + 2 * meta_units):
        codes = f16[..., base : base + code_units].view(torch.uint8)
        scales = f16[..., base + code_units : base + code_units + meta_units]
        offsets = f16[
            ..., base + code_units + meta_units : base + code_units + 2 * meta_units
        ]
        views += [codes, scales, offsets]
    return tuple(views)
