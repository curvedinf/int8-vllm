# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prompt's rows read the same whatever batch they sit in. The last rows of a
long sequence, computed alone (a prefix cache's tail) or as a short last chunk,
inside a 512-row batch (a mixed-policy chunk), a 1487-row batch (a prompt's last
chunk) and a 2048-row batch (a bulk chunk), are bit for bit the same through the
q4 prefill attention (the FlyDSL kernel: eight K/V segments at every batch size)
and through the sliding-window layers' AITER kernel with its program rows pinned
(AITER_UA_2D_BLOCKM=128, the glimmer15 launcher's default). Each chose its
summation shape from the batch before, and a cached prompt continued differently
from the same prompt prefilled cold."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import q4_gs32_zpf16 as Q

HEAD, QH, KVH = 128, 8, 1
needs_gpu = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs one ROCm GPU"
)
Q4 = pytest.importorskip(
    "aiter.ops.flydsl.kernels.gfx908_q4_gs32_prefill",
    reason="the FlyDSL kernels are not on PYTHONPATH",
)
AITER_UA = pytest.importorskip(
    "aiter.ops.triton.attention.unified_attention",
    reason="aiter is not on PYTHONPATH",
)
BATCHES = (9, 64, 79, 256, 512, 1024, 1487, 2048)


def _sequence(ctx, seed):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    pages = ctx // 128 + 1
    cache = torch.zeros((pages, KVH, 128, 160), dtype=torch.uint8, device=dev)
    views = Q.cache_views(cache, HEAD)
    k = torch.randn(pages * 128, KVH, HEAD, device=dev).bfloat16()
    v = torch.randn_like(k)
    Q.reshape_and_cache_q4_gs32(
        k, v, *views, torch.arange(0, k.shape[0], dtype=torch.int64, device=dev)
    )
    q = (torch.randn(ctx, QH, HEAD, device=dev) * 0.3).bfloat16()
    table = torch.arange(pages, dtype=torch.int32, device=dev).view(1, -1)
    # the window layers' cache holds the same K and V in their own layout
    return q, views, table, k.view(pages, 128, KVH, HEAD), v.view(pages, 128, KVH, HEAD)


def _tail(q, ctx, rows):
    dev = q.device
    return (
        q[ctx - rows : ctx].contiguous(),
        torch.tensor([0, rows], dtype=torch.int32, device=dev),
        torch.tensor([ctx], dtype=torch.int32, device=dev),
    )


@needs_gpu
@pytest.mark.parametrize("ctx", [22016, 110080])
def test_q4_prefill_rows_do_not_depend_on_the_batch(monkeypatch, ctx):
    monkeypatch.setenv("VLLM_Q4_ATTN_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_PREFILL_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "0")
    q, views, table, _, _ = _sequence(ctx, seed=5)

    def run(rows):
        tail, cu, used = _tail(q, ctx, rows)
        out = torch.empty_like(tail)
        Q.unified_attention_q4_gs32(
            tail,
            *views,
            out,
            cu_seqlens_q=cu,
            max_seqlen_q=rows,
            seqused_k=used,
            softmax_scale=HEAD**-0.5,
            block_table=table,
            max_seqlen_k=ctx,
        )
        torch.cuda.synchronize()
        return out

    assert Q._PREFILL_SEGMENTS == 8
    want = run(2048)
    for rows in BATCHES:
        got = run(rows)
        assert torch.equal(got.view(torch.int16), want[-rows:].view(torch.int16)), rows


@needs_gpu
def test_window_prefill_rows_do_not_depend_on_the_batch(monkeypatch):
    """The AITER kernel the 39 sliding-window layers run at prefill (BF16 K/V,
    page 128, window 2048), as the glimmer15 launcher configures it."""
    monkeypatch.setenv("AITER_UA_2D_BLOCKM", "128")
    monkeypatch.setenv("AITER_UA_2D_STAGES", "3")
    ctx = 22016
    q, _, table, k, v = _sequence(ctx, seed=5)
    used = torch.tensor([ctx], dtype=torch.int32, device=q.device)

    def run(rows):
        tail, cu, _ = _tail(q, ctx, rows)
        out = torch.empty_like(tail)
        AITER_UA.unified_attention(
            tail,
            k,
            v,
            out,
            cu_seqlens_q=cu,
            max_seqlen_q=rows,
            seqused_k=used,
            max_seqlen_k=ctx,
            softmax_scale=HEAD**-0.5,
            causal=True,
            window_size=(2047, 0),
            block_table=table,
            softcap=0.0,
            alibi_slopes=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=None,
            output_scale=None,
            k_scale_cache=None,
            v_scale_cache=None,
        )
        torch.cuda.synchronize()
        return out.clone()

    want = run(2048)
    for rows in BATCHES:
        got = run(rows)
        assert torch.equal(got.view(torch.int16), want[-rows:].view(torch.int16)), rows


@needs_gpu
def test_q4_prefill_rows_do_not_depend_on_where_their_chunk_ends(monkeypatch):
    """A query row's q4 prefill attention is the same whatever chunk it is
    computed in. The segments split the K/V range up to the row's own query
    block, never the chunk: splitting up to the sequence length (the chunk's
    end) gave the same rows 1.14 BF16 units apart between a chunk that ends
    at them and one that ends later, and a prompt prefilled in 512-token
    chunks continued differently from the same prompt in 2048-token chunks."""
    monkeypatch.setenv("VLLM_Q4_ATTN_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_PREFILL_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "0")
    dev = torch.device("cuda")
    torch.manual_seed(23)
    ctx, first, rows = 22080, 21000, 79
    pages = ctx // 128 + 2
    cache = torch.zeros((pages, KVH, 128, 160), dtype=torch.uint8, device=dev)
    views = Q.cache_views(cache, HEAD)
    n = pages * 128
    Q.reshape_and_cache_q4_gs32(
        torch.randn(n, KVH, HEAD, device=dev).bfloat16(),
        torch.randn(n, KVH, HEAD, device=dev).bfloat16(),
        *views,
        torch.arange(0, n, dtype=torch.int64, device=dev),
    )
    q = (torch.randn(n, QH, HEAD, device=dev) * 0.3).bfloat16()
    table = torch.arange(pages, dtype=torch.int32, device=dev).view(1, -1)

    def run(end):
        """The chunk [first, end); the output of its first ``rows`` rows."""
        qq = q[first:end].contiguous()
        out = torch.empty_like(qq)
        Q.unified_attention_q4_gs32(
            qq,
            *views,
            out,
            cu_seqlens_q=torch.tensor([0, end - first], dtype=torch.int32, device=dev),
            max_seqlen_q=end - first,
            seqused_k=torch.tensor([end], dtype=torch.int32, device=dev),
            softmax_scale=HEAD**-0.5,
            block_table=table,
            max_seqlen_k=end,
        )
        torch.cuda.synchronize()
        return out[:rows].clone()

    alone = run(first + rows)  # the chunk is exactly these rows
    for end in (21120, 21504, 22016, 22080):  # the same rows inside a longer chunk
        got = run(end)
        assert torch.equal(got.view(torch.int16), alone.view(torch.int16)), end
    # and a 128-aligned block as the first of a 512-row chunk against as its own chunk
    head = run(21120)[:128]
    assert torch.equal(run(21504)[:128].view(torch.int16), head.view(torch.int16))


@needs_gpu
def test_window_decode_rows_do_not_depend_on_the_batch(monkeypatch):
    """The 39 sliding-window layers at a decode step: the fork's Triton kernel on
    its 3D split-KV path with the window split over a fixed count of segments,
    as the backend calls it. A sequence's 8 query tokens give the same bits
    alone (C1) and beside sequences at other context lengths (C2, C5). The
    adaptive flash-decoding count chose 64 segments at C1 and 32 from C5, and
    the same rows came out 1.4 BF16 units apart."""
    from vllm.v1.attention.ops.triton_unified_attention import (
        unified_attention as triton_unified_attention,
    )

    monkeypatch.setenv("VLLM_UA_3D_MAXQ", "8")
    monkeypatch.setenv("VLLM_UA_3D_SPLIT_WINDOW", "1")
    monkeypatch.delenv("VLLM_UA_TILE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_DECODING_SPLITS", raising=False)
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        _SW_DECODE_SEGMENTS,
    )

    dev = torch.device("cuda")
    torch.manual_seed(13)
    page, ql, ctxs = 128, 8, (22016, 22144, 22368, 22784, 23296)
    pages = [c // page for c in ctxs]
    n = sum(pages) + 2
    k = torch.randn(n, page, KVH, HEAD, device=dev).bfloat16()
    v = torch.randn_like(k)
    q = (torch.randn(5, ql, QH, HEAD, device=dev) * 0.3).bfloat16()
    table = torch.zeros(5, max(pages), dtype=torch.int32, device=dev)
    for i, off in enumerate([0] + list(torch.cumsum(torch.tensor(pages), 0)[:-1])):
        table[i, : pages[i]] = torch.arange(off, off + pages[i], device=dev)
    seg = 64

    def run(idxs):
        qq = torch.cat([q[i] for i in idxs]).contiguous()
        out = torch.empty_like(qq)
        rows = qq.shape[0]
        triton_unified_attention(
            q=qq,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=torch.arange(0, rows + 1, ql, dtype=torch.int32, device=dev),
            max_seqlen_q=ql,
            seqused_k=torch.tensor(
                [ctxs[i] for i in idxs], dtype=torch.int32, device=dev
            ),
            max_seqlen_k=max(ctxs[i] for i in idxs),
            softmax_scale=HEAD**-0.5,
            causal=True,
            window_size=(2047, 0),
            block_table=table[idxs].contiguous(),
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=None,
            output_scale=None,
            k_scale_cache=None,
            v_scale_cache=None,
            seq_threshold_3D=256,
            num_par_softmax_segments=min(_SW_DECODE_SEGMENTS, seg),
            softmax_segm_output=torch.empty(
                (rows, QH, seg, HEAD), dtype=torch.float32, device=dev
            ),
            softmax_segm_max=torch.empty(
                (rows, QH, seg), dtype=torch.float32, device=dev
            ),
            softmax_segm_expsum=torch.empty(
                (rows, QH, seg), dtype=torch.float32, device=dev
            ),
        )
        torch.cuda.synchronize()
        at = idxs.index(0)
        return out[at * ql : (at + 1) * ql].clone()

    alone = run([0])
    for idxs in ([0, 1, 2, 3, 4], [0, 1, 2, 3], [4, 3, 2, 1, 0], [0, 4]):
        got = run(idxs)
        assert torch.equal(got.view(torch.int16), alone.view(torch.int16)), idxs
