# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A decode-shaped q4_gs32 attention (up to 8 query tokens a sequence) can take the
FlyDSL prefill kernel with a segment count fixed by its query blocks
(VLLM_Q4_DECODE_PREFILL=1, opt-in on VLLM_Q4_ATTN_FLYDSL=1): its output stays within a
few BF16 units of the decode kernel's at every batch size, short contexts and long
ones; the route is taken only for the shapes it is meant for and only when opted in;
the reserved buffers cover every launch the route takes."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import q4_gs32_zpf16 as Q

HEAD, QH, KVH = 128, 8, 1
needs_gpu = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs one ROCm GPU"
)
FLYDSL = pytest.importorskip(
    "aiter.ops.flydsl.kernels.gfx908_q4_gs32_prefill",
    reason="the FlyDSL kernels are not on PYTHONPATH",
)


def _case(c, ctx, ql, seed):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    pages = c * (ctx // 128) + 2
    cache = torch.zeros((pages, KVH, 128, 160), dtype=torch.uint8, device=dev)
    views = Q.cache_views(cache, HEAD)
    n = pages * 128
    Q.reshape_and_cache_q4_gs32(
        torch.randn(n, KVH, HEAD, device=dev).bfloat16(),
        torch.randn(n, KVH, HEAD, device=dev).bfloat16(),
        *views,
        torch.arange(0, n, 1, dtype=torch.int64, device=dev),
    )
    q = (torch.randn(c * ql, QH, HEAD, device=dev) * 0.3).bfloat16()
    cu = torch.tensor([i * ql for i in range(c + 1)], dtype=torch.int32, device=dev)
    seqused = torch.full((c,), ctx, dtype=torch.int32, device=dev)
    table = torch.arange(pages, dtype=torch.int32, device=dev)[
        : c * (ctx // 128)
    ].reshape(c, ctx // 128)
    return q, views, cu, seqused, table


def _run(t, ql, ctx):
    q, views, cu, seqused, table = t
    out = torch.empty_like(q)
    splits = 64
    kw = dict(
        seq_threshold_3D=256,
        num_par_softmax_segments=splits,
        softmax_segm_output=torch.empty(
            (q.shape[0], QH, splits, HEAD), dtype=torch.float32, device=q.device
        ),
        softmax_segm_max=torch.empty(
            (q.shape[0], QH, splits), dtype=torch.float32, device=q.device
        ),
        softmax_segm_expsum=torch.empty(
            (q.shape[0], QH, splits), dtype=torch.float32, device=q.device
        ),
    )
    Q.unified_attention_q4_gs32(
        q,
        *views,
        out,
        cu_seqlens_q=cu,
        max_seqlen_q=ql,
        seqused_k=seqused,
        softmax_scale=HEAD**-0.5,
        block_table=table,
        max_seqlen_k=ctx,
        **kw,
    )
    return out


@pytest.mark.parametrize(
    ("c", "ctx", "ql"),
    [
        (1, 1280, 8),
        (1, 22016, 8),
        (4, 110080, 8),
        (2, 64000, 4),
        (3, 198016, 7),
        (8, 110080, 8),
        (32, 22016, 8),
    ],
)
@needs_gpu
def test_decode_through_the_prefill_kernel_is_the_decode_kernel_within_units(
    monkeypatch, c, ctx, ql
):
    monkeypatch.setenv("VLLM_Q4_ATTN_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_PREFILL_FLYDSL", "1")
    t = _case(c, ctx, ql, seed=c * 31 + ctx % 97)
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "0")
    decode = _run(t, ql, ctx)
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "1")
    through = _run(t, ql, ctx)
    unit = decode.float().abs().max().item() * 2**-8
    off = (through.float() - decode.float()).abs().max().item() / unit
    assert off < 3.0, off


@needs_gpu
def test_decode_route_needs_the_short_query_and_the_row_budget(monkeypatch):
    """A prefill-shaped batch (more than 8 query tokens a sequence) never takes
    the route, nor a decode-shaped batch of more rows than the budget; the
    segments follow the query blocks (eight rows at GQA 8:1)."""
    monkeypatch.setenv("VLLM_Q4_ATTN_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "1")
    calls = []
    real = Q._q4_prefill_flydsl

    def spy(*args, **kwargs):
        taken = real(*args, **kwargs)
        calls.append((kwargs.get("segments"), args[0].shape[0], taken))
        return taken

    monkeypatch.setattr(Q, "_q4_prefill_flydsl", spy)
    t = _case(1, 1280, 8, seed=3)
    _run(t, 8, 1280)
    assert calls == [(128, 8, True)]
    calls.clear()
    # 40 sequences of 8 tokens: 320 query rows, past the budget of 256
    t = _case(40, 1280, 8, seed=4)
    _run(t, 8, 1280)
    assert calls == [], calls
    calls.clear()
    # 32 sequences of 8 tokens (C32 at NS=7): 256 rows, 32 query blocks, 16 segments
    t = _case(32, 1280, 8, seed=5)
    _run(t, 8, 1280)
    assert calls == [(16, 256, True)], calls


def test_segments_follow_the_query_blocks():
    """About 256 blocks a launch, a power of two from 16 to 128 segments."""
    assert [
        Q._decode_prefill_segments(b) for b in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32)
    ] == [
        128,
        128,
        64,
        64,
        32,
        32,
        16,
        16,
        16,
        16,
    ]


def test_the_route_is_opt_in(monkeypatch):
    """Off unless both switches are set; the buffers are reserved only then."""
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "1")
    monkeypatch.delenv("VLLM_Q4_ATTN_FLYDSL", raising=False)
    assert not Q._decode_prefill_route()
    monkeypatch.setenv("VLLM_Q4_ATTN_FLYDSL", "1")
    monkeypatch.delenv("VLLM_Q4_DECODE_PREFILL", raising=False)
    assert not Q._decode_prefill_route()
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "1")
    assert Q._decode_prefill_route()


def test_the_reserved_buffers_cover_every_launch_up_to_the_budget(monkeypatch):
    monkeypatch.setenv("VLLM_Q4_ATTN_FLYDSL", "1")
    monkeypatch.setenv("VLLM_Q4_DECODE_PREFILL", "1")
    device = torch.device("cpu")
    try:
        Q.reserve_decode_prefill_segments(device, QH, KVH)
        for rows in range(1, Q._DECODE_PREFILL_ROWS + 1):
            query_blocks = -(-rows // (Q._PREFILL_ROWS // (QH // KVH)))
            nseg = Q._decode_prefill_segments(query_blocks)
            assert Q._PREFILL_SEGM[("cpu", QH, nseg)][0].shape[0] >= rows, (rows, nseg)
        total = sum(
            sum(t.numel() * 4 for t in bufs)
            for key, bufs in Q._PREFILL_SEGM.items()
            if key[0] == "cpu"
        )
        assert total < 64 * 2**20, total
    finally:
        for key in [k for k in Q._PREFILL_SEGM if k[0] == "cpu"]:
            del Q._PREFILL_SEGM[key]
