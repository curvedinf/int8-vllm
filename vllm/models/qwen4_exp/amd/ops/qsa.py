# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import math
import os

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx908

    _GFX908 = on_gfx908()
else:
    _GFX908 = False

_MIN_QUERY_TILE = 16 if _GFX908 else 1


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SELECTION_KEYS: tl.constexpr,
    VISIBLE_ONLY: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    first_tile = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    if VISIBLE_ONLY:
        # The length-aware selector only reads the live prefix of each row.
        end_tile = tl.cdiv(tl.minimum(visible, num_columns), BLOCK_N)
        step = tl.num_programs(1)
    else:
        end_tile = first_tile + 1
        step = 1
        if first_tile * BLOCK_N >= visible:
            # ROCm topk reads the entire row, including graph padding.
            columns = first_tile * BLOCK_N + tl.arange(0, BLOCK_N)
            tl.store(
                logits_ptr + row * stride_logits_row + columns,
                -1 if SELECTION_KEYS else -float("inf"),
                mask=columns < num_columns,
            )
            return
    for tile in range(first_tile, end_tile, step):
        columns = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        valid = (
            (row < num_rows)
            & (columns < num_columns)
            & (columns < visible)
            & (request >= 0)
            & (request < num_requests)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + safe_logical_page * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        score = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for head in tl.static_range(0, NUM_HEADS):
            query = tl.load(
                q_ptr + row * stride_q_row + head * stride_q_head + dims * stride_q_dim,
                mask=dims < HEAD_DIM,
                other=0.0,
            ).to(tl.float32)
            keys = tl.load(
                k_cache_ptr
                + safe_physical_page[:, None] * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :] * stride_cache_dim,
                mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
            ).to(tl.float32)
            dot = tl.sum(keys * query[None, :], axis=1)
            score += tl.maximum(dot, 0.0)

        score /= score_divisor
        if SELECTION_KEYS:
            # QSA scores are nonnegative. Their IEEE bits sort by score, with
            # the smaller logical block winning ties in the low word.
            bits = score.to(tl.int32, bitcast=True).to(tl.int64)
            key = (bits << 32) | (0x7FFFFFFF - columns).to(tl.int64)
            output = tl.where(valid, key, -1)
        else:
            output = tl.where(valid, score, -float("inf"))
        # Only the visible columns are ever read (the selector scans
        # columns < visible); leaving the rest unwritten saves three quarters
        # of the 2.7 GB the full-width store would move per call.
        tl.store(
            logits_ptr + row * stride_logits_row + columns,
            output,
            mask=(row < num_rows) & (columns < visible),
        )


@triton.jit
def _qsa_mqa_paged_tiled_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    block_q,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SELECTION_KEYS: tl.constexpr,
) -> None:
    """Score BLOCK_Q query rows per program against shared key tiles.

    Rows of one request read the same compressed-key pages, so the per-head
    dots become matrix products of [BLOCK_Q, HEAD_DIM] by [HEAD_DIM, BLOCK_N]
    instead of per-row vector reductions. A row block that spans requests
    (mixed batches) scores one row at a time with 16-row padded dots. Scores
    match _qsa_mqa_paged_kernel up to the fp32 summation order.
    """
    row_block = tl.program_id(0)
    first_tile = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_Q)
    rows = row_block * BLOCK_Q + lanes
    row_ok = rows < num_rows
    request = tl.load(token_to_req_ptr + rows, mask=row_ok, other=-1)
    active = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(query_positions_ptr + rows, mask=row_ok, other=0)
    length = tl.load(sequence_lengths_ptr + safe_request, mask=active, other=0)
    visible = tl.minimum((position + 1) // COMPRESS_RATIO, length // COMPRESS_RATIO)
    if first_tile == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_ok)
    dims = tl.arange(0, BLOCK_D)
    dim_ok = dims < HEAD_DIM
    end_tile = tl.cdiv(tl.minimum(tl.max(visible, axis=0), num_columns), BLOCK_N)
    step = tl.num_programs(1)
    uniform = tl.min(request, axis=0) == tl.max(request, axis=0)
    for tile in range(first_tile, end_tile, step):
        columns = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        col_ok = columns < num_columns
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        page_ok = col_ok & (logical_page < PAGE_TABLE_WIDTH)
        if uniform:
            request0 = tl.min(safe_request, axis=0)
            physical = tl.load(
                page_table_ptr
                + request0 * stride_table_req
                + logical_page * stride_table_page,
                mask=page_ok,
                other=-1,
            )
            page_valid = page_ok & (physical >= 0) & (physical < num_pages)
            keys = tl.load(
                k_cache_ptr
                + tl.maximum(physical, 0).to(tl.int64)[:, None] * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :] * stride_cache_dim,
                mask=page_valid[:, None] & dim_ok[None, :],
                other=0.0,
            )
            keys_t = tl.trans(keys)
            score = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
            for head in tl.static_range(0, NUM_HEADS):
                query = tl.load(
                    q_ptr
                    + rows[:, None] * stride_q_row
                    + head * stride_q_head
                    + dims[None, :] * stride_q_dim,
                    mask=row_ok[:, None] & dim_ok[None, :],
                    other=0.0,
                )
                score += tl.maximum(tl.dot(query, keys_t), 0.0)
            valid = (row_ok & active)[:, None] & (
                col_ok & (columns < visible[:, None])
            ) & page_valid[None, :]
        else:
            score = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
            valid = (row_ok & active)[:, None] & col_ok[None, :] & (
                columns[None, :] < visible[:, None]
            )
            padded = tl.arange(0, 16)
            for r in range(0, block_q):
                pick = lanes == r
                row_r = tl.sum(tl.where(pick, rows, 0), axis=0)
                request_r = tl.sum(tl.where(pick, safe_request, 0), axis=0)
                visible_r = tl.sum(tl.where(pick, visible, 0), axis=0)
                physical_r = tl.load(
                    page_table_ptr
                    + request_r * stride_table_req
                    + logical_page * stride_table_page,
                    mask=page_ok,
                    other=-1,
                )
                page_valid_r = page_ok & (physical_r >= 0) & (physical_r < num_pages)
                keys_r = tl.load(
                    k_cache_ptr
                    + tl.maximum(physical_r, 0).to(tl.int64)[:, None]
                    * stride_cache_block
                    + page_offset[:, None] * stride_cache_token
                    + dims[None, :] * stride_cache_dim,
                    mask=page_valid_r[:, None] & dim_ok[None, :],
                    other=0.0,
                )
                query_r = tl.load(
                    q_ptr
                    + row_r * stride_q_row
                    + (padded % NUM_HEADS)[:, None] * stride_q_head
                    + dims[None, :] * stride_q_dim,
                    mask=dim_ok[None, :],
                    other=0.0,
                )
                dots = tl.dot(query_r, tl.trans(keys_r))
                score_r = tl.sum(
                    tl.where((padded < NUM_HEADS)[:, None], tl.maximum(dots, 0.0), 0.0),
                    axis=0,
                )
                score = tl.where(pick[:, None], score_r[None, :], score)
                valid = tl.where(
                    pick[:, None],
                    (col_ok & (columns < visible_r) & page_valid_r)[None, :],
                    valid,
                )
        score = score / score_divisor
        if SELECTION_KEYS:
            bits = score.to(tl.int32, bitcast=True).to(tl.int64)
            key = (bits << 32) | (0x7FFFFFFF - columns)[None, :].to(tl.int64)
            output = tl.where(valid, key, -1)
        else:
            output = tl.where(valid, score, -float("inf"))
        # Only the visible columns are ever read (see the per-row kernel).
        tl.store(
            logits_ptr + rows[:, None] * stride_logits_row + columns[None, :],
            output,
            mask=row_ok[:, None] & (columns[None, :] < visible[:, None]),
        )


@triton.jit
def _qsa_all_visible_blocks(
    table, request_ids, positions, lengths, blocks, table_stride, page_stride,
    num_requests,
    num_pages, TABLE_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr,
    RATIO: tl.constexpr, K: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(request_ids + row)
    pos = tl.load(positions + row)
    active = (request >= 0) & (request < num_requests)
    req = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    length = tl.load(lengths + req, mask=active, other=0)
    ids = tl.arange(0, K)
    page = ids // PAGE_SIZE
    valid = (ids < tl.minimum((pos + 1) // RATIO, length // RATIO)) & (
        page < TABLE_WIDTH
    )
    physical = tl.load(
        table + req * table_stride + page * page_stride, mask=valid, other=-1
    )
    valid &= (physical >= 0) & (physical < num_pages)
    # Compact real groups in chronological order, including a partially
    # populated block table. Every lane writes a unique output column.
    count = tl.cumsum(valid.to(tl.int32), axis=0)
    dest = tl.where(valid, count - 1, tl.sum(valid.to(tl.int32), 0) + ids - count)
    tl.store(blocks + row * K + dest, tl.where(valid, ids, -1))


@triton.jit
def _qsa_partition_topk(
    keys,
    lengths,
    partial,
    columns,
    PARTS: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    visible = tl.maximum(0, tl.minimum(tl.load(lengths + row), columns))
    per_part = tl.cdiv(visible, PARTS)
    first = part * per_part
    end = tl.minimum(visible, first + per_part)
    ranks = tl.arange(0, K)
    base = keys + row * columns
    if per_part <= K:
        best = tl.load(base + first + ranks, first + ranks < end, -1)
    else:
        lane = tl.arange(0, TILE)
        tile = tl.load(base + first + lane, first + lane < end, -1)
        best = tl.topk(tile, K)
        for start in range(first + TILE, end, TILE):
            tile = tl.load(base + start + lane, start + lane < end, -1)
            other = tl.topk(tile, K)
            # Merge the two descending lists. Mirroring one list gives a
            # bitonic sequence whose upper half consists of the paired maxima.
            upper = tl.maximum(best, tl.gather(other, K - 1 - ranks, axis=0))
            best = tl.bitonic_merge(upper, descending=True)
    tl.store(partial + (row * PARTS + part) * K + ranks, best)


@triton.jit
def _qsa_merge_topk(partial, blocks, PARTS: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    keys = tl.load(partial + row * (PARTS * K) + tl.arange(0, PARTS * K))
    best = tl.topk(keys, K)
    idx = 0x7FFFFFFF - (best.to(tl.int32) & 0x7FFFFFFF)
    ordered = tl.sort(tl.where(best >= 0, idx, 0x7FFFFFFF))
    tl.store(
        blocks + row * K + tl.arange(0, K), tl.where(ordered == 0x7FFFFFFF, -1, ordered)
    )


@triton.jit
def _qsa_radix_reg_topk_kernel(
    keys_ptr,
    lengths_ptr,
    blocks_ptr,
    stride_keys_row,
    stride_blocks_row,
    columns,
    k_sel,
    K: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    """Exact top-k over each row's visible prefix without sorting.

    The visible keys are held in registers and the k-th largest key is found
    digit by digit (8-bit digits, most significant first). Keys are
    (score bits << 32) | (0x7FFFFFFF - column) and all distinct, so the keys
    >= the k-th largest are exactly the selection. Each digit's threshold is
    a binary search over the 256 digit values with one reduction per step,
    which costs far less than histogram atomics; once a digit's bucket holds
    no more keys than are still needed the remaining digits cannot change the
    selection. Output: columns ascending with -1 padding, like the bitonic
    partition/merge selector.
    """
    row = tl.program_id(0)
    visible = tl.maximum(0, tl.minimum(tl.load(lengths_ptr + row), columns))
    slots = tl.arange(0, K)
    if visible <= k_sel:
        tl.store(blocks_ptr + row * stride_blocks_row + slots, slots, mask=slots < visible)
        tl.store(blocks_ptr + row * stride_blocks_row + slots, -1, mask=(slots >= visible) & (slots < k_sel))
        return
    lane = tl.arange(0, TILE)
    key = tl.load(keys_ptr + row * stride_keys_row + lane, mask=lane < visible, other=-1)
    need = k_sel
    prefix = tl.zeros((), dtype=tl.int64)
    done = k_sel <= 0
    rem = 64  # bits below the fixed prefix; the threshold is prefix << rem
    for level in range(0, 8):
        shift = 56 - 8 * level
        # Level 0 has no fixed prefix: shifting by 63 leaves the (zero) sign bit.
        in_group = (key >= 0) & ((key >> tl.minimum(shift + 8, 63)) == prefix) & (done == 0)
        digit = tl.where(in_group, (key >> shift) & 0xFF, -1).to(tl.int32)
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), 256, dtype=tl.int32)
        for step in range(0, 8):
            mid = (lo + hi) // 2
            count = tl.sum((digit >= mid).to(tl.int32), 0)
            take_mid = count >= need
            lo = tl.where(take_mid, mid, lo)
            hi = tl.where(take_mid, hi, mid)
        gt_star = tl.sum((digit >= lo + 1).to(tl.int32), 0)
        bucket = tl.sum((digit >= lo).to(tl.int32), 0) - gt_star
        finished = done | (bucket <= need - gt_star)
        d_star = tl.where(done, 0, lo)
        need = tl.where(done, need, need - gt_star)
        prefix = tl.where(done, prefix, (prefix << 8) | d_star.to(tl.int64))
        rem = tl.where(done, rem, shift)
        done = finished
    take = (key >= 0) & (key >= (prefix << rem))
    # Columns ascend with the lane, so a prefix sum of the selection gives
    # each taken column its output rank; no sort is needed.
    col = 0x7FFFFFFF - (key & 0xFFFFFFFF).to(tl.int32)
    rank = tl.cumsum(take.to(tl.int32), 0) - 1
    tl.store(blocks_ptr + row * stride_blocks_row + rank, col, mask=take)
    tl.store(blocks_ptr + row * stride_blocks_row + slots, -1, mask=slots >= k_sel)


def _select_visible_qsa_blocks_radix(keys, lengths, blocks) -> bool:
    """Radix selector; False when a row's visible count exceeds the register tile."""
    rows, width = keys.shape
    k = blocks.shape[1]
    if rows == 0:
        return True
    if keys.stride(1) != 1 or lengths.dtype != torch.int32:
        return False
    # Only the visible prefix of each row is read, so the tile has to cover
    # the largest visible count; this is the one host sync on this path.
    max_visible = int(lengths.max())
    if max_visible > 16384:
        return False
    tile = max(triton.next_power_of_2(max(max_visible, 1)), triton.next_power_of_2(k))
    _qsa_radix_reg_topk_kernel[(rows,)](
        keys, lengths, blocks, keys.stride(0), blocks.stride(0), width, min(k, width),
        K=triton.next_power_of_2(k), TILE=tile, num_warps=8, num_stages=1,
    )
    return True


def _select_visible_qsa_blocks(keys, lengths, blocks):
    """Keep the global top-k from disjoint visible ranges, then order by position."""
    if os.environ.get("VLLM_QSA_RADIX_TOPK", "1") != "0" and _select_visible_qsa_blocks_radix(keys, lengths, blocks):
        return
    rows, width = keys.shape
    k = blocks.shape[1]
    parts = min(16, triton.next_power_of_2(triton.cdiv(width, 2 * k)))
    partial = torch.empty((rows, parts, k), device=keys.device, dtype=keys.dtype)
    _qsa_partition_topk[(rows, parts)](
        keys, lengths, partial, width, parts, k, 2 * k, num_warps=4
    )
    _qsa_merge_topk[(rows,)](partial, blocks, parts, k, num_warps=8)


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=(row < rows) & is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_s_block,
    stride_s_token,
    stride_s_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G128: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if G128:
            base = (
                safe_page * stride_s_block
                + page_offset * stride_s_token
                + kv_head * stride_s_head
            )
            groups = dim_offsets // 128
            ks = tl.load(
                k_scale_ptr + base[None, :] + groups[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            vs = tl.load(
                v_scale_ptr + base[:, None] + groups[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            keys = (keys.to(tl.float32) * ks).to(query.dtype)
            values = (values.to(tl.float32) * vs).to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def _flydsl_score_enabled(
    selection_keys: bool, visible_only: bool, q: torch.Tensor, k_cache: torch.Tensor
) -> bool:
    """FlyDSL MFMA scorer (int8-aiter gfx908_qsa_indexer_score); gfx908 default.

    VLLM_QSA_FLYDSL_SCORE=0 disables it (and gives the Triton reference for
    tests: without it this function routes to the FlyDSL kernel itself). One
    block per sixteen query rows holds the sixty-four Q rows in MFMA A-operand
    registers and stages each sixty-four-key tile once into LDS; 2.7x the
    Triton tiled scorer. Bit-identical to it on uniform row blocks, within one
    fp32 ulp where Triton takes its one-row path (both within 1.5e-6 of an
    fp64 reference). Blocks spanning requests score one wavefront per token.
    The wrapper narrows int64 metadata (logical_positions is int64) to int32.
    """
    if os.environ.get("VLLM_QSA_FLYDSL_SCORE", "1" if _GFX908 else "0") != "1":
        return False
    return (
        selection_keys
        and visible_only
        and q.is_cuda
        and q.dtype == torch.float16
        and k_cache.dtype == torch.float16
        and q.shape[1] == 4
        and q.shape[2] == 128
        and q.stride(2) == 1
        and k_cache.stride(3) == 1
    )


def _tiled_score_enabled(
    selection_keys: bool, visible_only: bool, q: torch.Tensor
) -> bool:
    """Query-tiled scoring for selection runs; gfx908 default.

    VLLM_QSA_TILED_SCORE=0 disables it.

    Rows of one request share the compressed-key pages; a row block that
    spans requests takes the kernel's one-row-at-a-time path.
    """
    default = "1" if _GFX908 else "0"
    if os.environ.get("VLLM_QSA_TILED_SCORE", default) != "1":
        return False
    return (
        selection_keys
        and visible_only
        and q.shape[0] >= 32
        and 1 <= q.shape[1] <= 8
        and q.shape[2] in (64, 128, 256)
    )


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    *,
    selection_keys: bool = False,
    visible_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score compressed keys, optionally initializing only each row's visible prefix."""
    _validate_mqa(q)
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA scoring requires a GPU and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (not all(k_cache.shape[:2]) or not all(page_table.shape)):
        raise ValueError("QSA paged scoring cache and page table must be nonempty")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    logits = torch.empty(
        (q.shape[0], columns),
        dtype=torch.int64 if selection_keys else torch.float32,
        device=q.device,
    )
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    block_n = 32
    column_tiles = triton.cdiv(columns, block_n)
    if visible_only:
        column_tiles = min(column_tiles, 128)
    if _flydsl_score_enabled(selection_keys, visible_only, q, k_cache):
        from aiter.ops.flydsl.kernels.gfx908_qsa_indexer_score import (
            qsa_indexer_score,
        )

        qsa_indexer_score(
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            logits,
            visible_blocks,
            compress_ratio,
            score_divisor,
        )
        return logits, visible_blocks
    if _tiled_score_enabled(selection_keys, visible_only, q):
        block_q, block_n = 32, 64
        tiles = min(triton.cdiv(columns, block_n), 128)
        _qsa_mqa_paged_tiled_kernel[(triton.cdiv(q.shape[0], block_q), tiles)](
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(3),
            page_table.stride(0),
            page_table.stride(1),
            logits.stride(0),
            q.shape[0],
            columns,
            k_cache.shape[0],
            page_table.shape[0],
            float(score_divisor),
            block_q,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_Q=block_q,
            BLOCK_N=block_n,
            BLOCK_D=triton.next_power_of_2(q.shape[2]),
            COMPRESS_RATIO=compress_ratio,
            SELECTION_KEYS=selection_keys,
            num_warps=4,
            num_stages=1,
        )
        return logits, visible_blocks
    _qsa_mqa_paged_kernel[(q.shape[0], column_tiles)](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        SELECTION_KEYS=selection_keys,
        VISIBLE_ONLY=visible_only,
        num_warps=4,
    )
    return logits, visible_blocks


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand compressed blocks and compact the causal tail of the open group."""
    if not block_indices.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA index expansion requires a GPU and Triton")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA expansion output has an invalid shape")
    if not block_indices.shape[0]:
        return out
    column_block = 256
    _expand_qsa_indices_kernel[
        (block_indices.shape[0], triton.cdiv(output_width, column_block))
    ](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )
    return out


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    max_seq_len: int | None = None,
    mi100_verify: bool = False,
) -> torch.Tensor:
    """Select causal QSA tokens using the host's batch length bound when available."""
    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    columns = page_table.shape[1] * k_cache.shape[1]
    if max_seq_len is not None:
        columns = min(columns, -(-max_seq_len // compress_ratio))
        if columns == 0:
            return out.fill_(-1)
    block_topk = token_topk // compress_ratio
    use_partitions = _GFX908 and block_topk == 512
    if use_partitions and max_seq_len is not None and max_seq_len <= token_topk:
        # Every visible complete group fits. The result is independent of the
        # Q/K scores; the side caches still receive their normal updates.
        blocks = torch.empty((rows, block_topk), device=q.device, dtype=torch.int32)
        _qsa_all_visible_blocks[(rows,)](
            page_table, token_to_req, query_positions, sequence_lengths, blocks,
            page_table.stride(0),
            page_table.stride(1),
            page_table.shape[0],
            k_cache.shape[0],
            page_table.shape[1], k_cache.shape[1], compress_ratio, block_topk,
        )
        return expand_qsa_block_indices_cuda(
            blocks, query_positions, sequence_lengths, token_to_req,
            compress_ratio, token_topk, out,
        )
    score_bytes = 8 if _GFX908 else 4
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * score_bytes, 1))
    chunk_rows = min(rows, rows_per_chunk)
    blocks_buffer = torch.empty(
        (chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        logits, visible_blocks = qsa_mqa_paged(
            q[row_slice],
            k_cache,
            page_table,
            token_to_req[row_slice],
            query_positions[row_slice],
            sequence_lengths,
            compress_ratio,
            num_columns=columns,
            selection_keys=_GFX908,
            visible_only=use_partitions,
        )
        blocks = blocks_buffer[: row_end - row_start]
        use_cooperative_topk = (
            current_platform.is_cuda()
            and blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        if (
            mi100_verify
            and use_partitions
            and compress_ratio == 4
            and 8 <= rows <= 128
            and columns > 8 * 1024
            and out.stride(1) == 1
        ):
            from .qsa_decode import select_decode_tokens

            select_decode_tokens(
                logits,
                visible_blocks,
                query_positions[row_slice],
                sequence_lengths,
                token_to_req[row_slice],
                out[row_slice],
            )
            continue
        if use_partitions:
            _select_visible_qsa_blocks(logits, visible_blocks, blocks)
        elif _GFX908:
            # At native context the split ROCm top-k can emit the same set
            # in different orders and pick different members at a cutoff
            # tie. Both change target logits. Select unique keys and feed
            # attention in causal order, as in the dense reference mask.
            k = min(block_topk, columns)
            values, indices = logits.topk(k, sorted=False)
            chronological = torch.where(values >= 0, indices, columns).sort().values
            blocks[:, :k].copy_(chronological.masked_fill(chronological == columns, -1))
            blocks[:, k:].fill_(-1)
        elif use_cooperative_topk:
            torch.ops._C.cooperative_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        elif current_platform.is_cuda():
            torch.ops._C.persistent_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        else:
            ops.top_k_per_row_decode(
                logits,
                1,
                visible_blocks,
                blocks,
                blocks.shape[0],
                logits.stride(0),
                logits.stride(1),
                block_topk,
            )
        expand_qsa_block_indices_cuda(
            blocks,
            query_positions[row_slice],
            sequence_lengths,
            token_to_req[row_slice],
            compress_ratio,
            token_topk,
            out[row_slice],
        )
    return out


@triton.jit
def _copy_qsa_prefill_pages(
    k, v, ks, vs, table, lengths, dest_k, dest_v,
    k_block, k_slot, k_head, s_block, s_slot, s_head, table_row, table_col,
    NHEAD: tl.constexpr, DIM: tl.constexpr, SOURCE_PAGE: tl.constexpr,
    TOKENS_PER_REQUEST: tl.constexpr, TILE: tl.constexpr,
):
    req, head = tl.program_id(1), tl.program_id(2)
    token = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, DIM)
    valid = token < tl.load(lengths + req)
    page = tl.load(
        table + req * table_row + token // SOURCE_PAGE * table_col, valid, other=0
    ).to(tl.int64)
    pos = token % SOURCE_PAGE
    base = page * k_block + pos * k_slot + head * k_head
    sbase = page * s_block + pos * s_slot + head * s_head
    index = base[:, None] + channel[None, :]
    scales = sbase[:, None] + channel[None, :] // 128
    kval = tl.load(k + index, valid[:, None], other=0).to(tl.float32)
    vval = tl.load(v + index, valid[:, None], other=0).to(tl.float32)
    kscale = tl.load(ks + scales, valid[:, None], other=0)
    vscale = tl.load(vs + scales, valid[:, None], other=0)
    target = ((req * TOKENS_PER_REQUEST + token) * NHEAD + head) * DIM
    off = target[:, None] + channel[None, :]
    tl.store(dest_k + off, kval * kscale)
    tl.store(dest_v + off, vval * vscale)


def qsa_aiter_prefill(
    q, k, v, ks, vs, table, offsets, lengths, max_q, max_k, out, scale
):
    """Read the active G128 prefix into AITER unified attention's layout."""
    from aiter.ops.triton.unified_attention import unified_attention

    # AITER expects one scale per KV head. The target has two independent
    # G128 scales, so convert just the pages used in this short prefill step.
    block = 32
    seqs, heads, dim = lengths.shape[0], k.shape[2], q.shape[-1]
    pages_per_seq = triton.cdiv(max_k, block)
    pages = seqs * pages_per_seq
    transient = q.new_empty((2, pages, block, heads, dim))
    dense_k, dense_v = transient.unbind()
    dense_table = torch.arange(pages, device=q.device, dtype=torch.int32).view(seqs, -1)
    extent = pages_per_seq * block
    _copy_qsa_prefill_pages[(extent // 16, seqs, heads)](
        k, v, ks, vs, table, lengths, dense_k, dense_v,
        *k.stride()[:3], *ks.stride()[:3], *table.stride(),
        heads, dim, k.shape[1], extent, 16,
    )
    unified_attention(
        q=q, k=dense_k, v=dense_v, out=out, cu_seqlens_q=offsets,
        max_seqlen_q=max_q, seqused_k=lengths, max_seqlen_k=max_k,
        softmax_scale=scale, causal=True, window_size=(-1, -1),
        block_table=dense_table, softcap=0.0, q_descale=None, k_descale=None,
        v_descale=None,
    )


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    scales: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run sparse GQA over floating or G128 INT8 paged K/V."""
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires a GPU and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype in (torch.bfloat16, torch.float16)
    if scales is None:
        assert q.dtype == k_cache.dtype == v_cache.dtype
        ks, vs = k_cache, v_cache
    else:
        ks, vs = scales
        assert head_dim % 128 == 0 and k_cache.dtype == v_cache.dtype == torch.int8
        assert ks.shape == vs.shape == (*k_cache.shape[:3], head_dim // 128)
        assert ks.stride() == vs.stride() and ks.stride(-1) == 1
        assert ks.device == vs.device == q.device
        assert ks.dtype == vs.dtype == torch.float16
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    if not q.shape[0]:
        return out

    dump = os.environ.get("VLLM_QSA_DUMP_INDICES")
    if dump and q.shape[0] >= 4096 and not os.path.exists(dump):
        # Research hook: the first prefill-sized selection, for overlap analysis.
        torch.save(
            {
                "logical_indices": logical_indices.cpu(),
                "token_to_req": token_to_req.cpu(),
                "q_shape": tuple(q.shape),
            },
            dump,
        )
    group_size = q.shape[1] // k_cache.shape[2]
    # CDNA1 MFMA needs at least 16 rows. Mask the padded query heads.
    block_m = max(
        triton.next_power_of_2(group_size),
        16 if scales is not None else _MIN_QUERY_TILE,
    )
    base_programs = q.shape[0] * k_cache.shape[2]
    small_profile_limit = 8 if block_m <= 8 else 4

    # Tuned on GB300 for the Qwen-Air TP1, TP2, and TP4 attention shapes.
    # Narrow tiles favor decode; wide tiles improve throughput for prefill.
    if base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2
    # gfx942 and gfx950 have a 64 KiB LDS limit. One software-pipelining
    # stage keeps the wide TP4 tile within that shared-memory budget.
    partial_stages = 1 if current_platform.is_rocm() else 2

    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        ks,
        vs,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        G128=scales is not None,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=partial_warps,
        num_stages=partial_stages,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


_UNION_WORKSPACE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _qsa_union_workspace(groups: int, device: torch.device):
    """Persistent planner output buffers, grown to the largest batch seen.

    Per-call torch.empty of the 72 MB planner outputs let the caching
    allocator recycle that memory while kernels on other streams (the EP
    all-to-all) still used it; a persistent buffer keeps it out of the pool.
    """
    key = str(device)
    cached = _UNION_WORKSPACE.get(key)
    if cached is not None and cached[0].shape[0] >= groups:
        return cached
    from aiter.ops.qsa_union import QSA_UNION_CAP

    cap = QSA_UNION_CAP
    ws = (
        torch.empty((groups, cap), dtype=torch.int32, device=device),
        torch.empty((groups, 2, cap), dtype=torch.int32, device=device),
        torch.empty((groups,), dtype=torch.int32, device=device),
    )
    _UNION_WORKSPACE[key] = ws
    return ws


def qsa_union_paged_attention(
    q: torch.Tensor,
    cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    scale: float,
) -> bool:
    """gfx908 union sparse attention over int8 G128 paged K/V; False = not used.

    Sixteen consecutive query rows share the union of their selected blocks:
    one planner pass builds the union with per-(query, token) masks, then one
    kernel dequantizes each K/V tile once and runs full 16x16x16 MFMA
    tiles. Per-element numerics equal the Triton path (fp16 products, fp32
    accumulation); the softmax tile order differs. Falls back (returns False)
    if any group's union overflows the planner table. ``VLLM_QSA_UNION_IMPL``
    and ``VLLM_QSA_UNION_PLAN`` select the attention and planner kernels:
    ``hip`` (default, int8-aiter module_qsa_union) or ``flydsl`` (the
    bit-exact FlyDSL ports).
    """
    attn_impl = os.environ.get("VLLM_QSA_UNION_IMPL", "hip")
    plan_impl = os.environ.get("VLLM_QSA_UNION_PLAN", "hip")
    rows = q.shape[0]
    groups = (rows + 15) // 16
    pages, masks, counts = _qsa_union_workspace(groups, q.device)
    # The planner resolves each block to its cache slot (physical page and
    # token offset), so the attention kernel's fetch is one dependent load.
    if plan_impl == "flydsl":
        from aiter.ops.flydsl.kernels.gfx908_qsa_union_plan import qsa_union_plan as fly_plan

        fly_plan(
            logical_indices,
            token_to_req,
            block_table,
            cache.shape[2],
            cache.shape[0],
            pages=pages,
            masks=masks,
            counts=counts,
        )
    else:
        from aiter.ops.qsa_union import qsa_union_plan

        qsa_union_plan(
            logical_indices,
            pages,
            masks,
            counts,
            token_to_req,
            block_table,
            cache.shape[2],
            cache.shape[0],
        )
    # Overflow (a group's union exceeding the table) falls back to the Triton
    # kernel; the check is a host sync. Diagnostic switch to skip it.
    if os.environ.get("VLLM_QSA_UNION_NO_SYNC", "0") != "1" and int(counts.min()) < 0:
        return False
    if attn_impl == "flydsl":
        from aiter.ops.flydsl.kernels.gfx908_qsa_union_attn import qsa_union_attn as fly_attn

        fly_attn(
            q,
            cache,
            cache.shape[3] // 2,
            pages,
            masks,
            counts,
            out,
            scale * 1.4426950408889634,
        )
    else:
        from aiter.ops.qsa_union import qsa_union_attn

        qsa_union_attn(q, cache, pages, masks, counts, out, scale * 1.4426950408889634)
    logger.info_once(
        "QSA union sparse attention engaged (gfx908, cache %s, %d union blocks, attn %s, plan %s)",
        tuple(cache.shape),
        int(counts.max()),
        attn_impl,
        plan_impl,
    )
    return True


def _qsa_union_path(
    q: torch.Tensor,
    cache: torch.Tensor,
    num_tokens: int,
    max_query_len: int,
) -> bool:
    if os.environ.get("VLLM_QSA_UNION", "1") == "0":
        return False
    # The ROCm platform reports gfx908 as capability (9, 0), the same as
    # gfx90a, so key off the GCN arch name.
    arch = getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "")
    if not arch.startswith("gfx908"):
        return False
    min_rows = int(os.environ.get("VLLM_QSA_UNION_MIN_ROWS", "256"))
    # Prefill chunks only: the union needs many consecutive rows of one
    # request, and the kernel is specialized for the TP4 QSA shapes.
    only_pages = os.environ.get("VLLM_QSA_UNION_ONLY_PAGES")
    if only_pages and cache.shape[0] != int(only_pages):
        return False
    ok = (
        num_tokens >= min_rows
        and max_query_len >= 16
        and q.shape[1] == 4
        and q.shape[2] == 256
        and cache.dtype == torch.int8
        and cache.dim() == 4
        and cache.shape[1] == 1
        and cache.shape[2] % 4 == 0
    )
    if not ok:
        logger.info_once(
            "QSA union sparse attention skipped: rows %d max_query_len %d q %s "
            "cache %s %s min_rows %d",
            num_tokens,
            max_query_len,
            tuple(q.shape),
            tuple(cache.shape),
            cache.dtype,
            min_rows,
        )
    return ok


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA cache stores require a GPU and Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA compression requires a GPU and Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
]
