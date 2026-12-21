# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A sliding-window decode on the 3D split-KV path of the Triton unified kernel:
with ``VLLM_UA_3D_SPLIT_WINDOW`` the segments partition the window the pruning
kept, so a long context's window is split like a short one's, and the outputs
stay within one BF16 unit of the un-split kernel's."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

HEAD, QH, KVH = 128, 8, 1


def _case(c, ctx, ql, block, seed):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    pages = c * ctx // block + c + 2
    k = torch.randn((pages, block, KVH, HEAD), device=dev).bfloat16()
    v = torch.randn_like(k)
    q = (torch.randn(c * ql, QH, HEAD, device=dev) * 0.3).bfloat16()
    cu = torch.tensor([i * ql for i in range(c + 1)], dtype=torch.int32, device=dev)
    seqused = torch.full((c,), ctx, dtype=torch.int32, device=dev)
    table = torch.randperm(pages - c - 2, device=dev)[: c * ctx // block].to(
        torch.int32
    )
    table = table.reshape(c, ctx // block)
    return q, k, v, cu, seqused, table


def _run(t, ql, ctx, c, splits):
    q, k, v, cu, seqused, table = t
    out = torch.empty_like(q)
    kw = dict(
        cu_seqlens_q=cu,
        max_seqlen_q=ql,
        seqused_k=seqused,
        max_seqlen_k=ctx,
        softmax_scale=HEAD**-0.5,
        causal=True,
        window_size=(2047, 0),
        block_table=table,
        softcap=0.0,
        kv_quant_mode=KVQuantMode.NONE,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        sinks=None,
        output_scale=None,
        k_scale_cache=None,
        v_scale_cache=None,
    )
    if splits:
        rows = q.shape[0]
        kw |= dict(
            seq_threshold_3D=256,
            num_par_softmax_segments=splits,
            max_flash_decoding_splits=splits,
            softmax_segm_output=torch.empty(
                (rows, QH, splits, HEAD), dtype=torch.float32, device=q.device
            ),
            softmax_segm_max=torch.empty(
                (rows, QH, splits), dtype=torch.float32, device=q.device
            ),
            softmax_segm_expsum=torch.empty(
                (rows, QH, splits), dtype=torch.float32, device=q.device
            ),
        )
    unified_attention(q=q, k=k, v=v, out=out, **kw)
    return out


def _fp32_reference(t, ql, ctx, c, window=2048):
    """A dense FP32 softmax over each query's own window, the keys gathered by
    the block table (the queries are the last ``ql`` tokens of the context)."""
    q, k, v, _, _, table = t
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for s in range(c):
        first = ctx - window - ql + 1  # the earliest key any query here can see
        pos = torch.arange(first, ctx, device=q.device)
        kb, off = table[s, pos // 32], pos % 32
        ks, vs = k[kb, off, 0].float(), v[kb, off, 0].float()
        for t in range(ql):
            last = ctx - ql + t + 1
            m = (pos >= last - window) & (pos < last)
            sc = (q[s * ql + t].float() @ ks[m].T) / (HEAD**0.5)
            out[s * ql + t] = torch.softmax(sc, dim=-1) @ vs[m]
    return out


def _units_off(out, ref):
    """The largest error in BF16 units of the reference's largest value."""
    unit = ref.abs().max().item() * 2**-8
    return (out.float() - ref).abs().max().item() / unit


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
@pytest.mark.parametrize(
    ("c", "ctx", "ql"),
    [
        (1, 22016, 4),
        (1, 198016, 8),
        (4, 198016, 4),
        (2, 3008, 1),
        (3, 64000, 7),  # an odd query length: its last token's window is 64 whole tiles
        (1, 64000, 5),
        (1, 64000, 3),
    ],
)
def test_window_split_is_the_unsplit_kernel_within_its_own_rounding(
    monkeypatch, c, ctx, ql
):
    """The split's error against FP32 is the un-split kernel's own: about one
    BF16 unit of the largest output, where the kernel rounds P to BF16."""
    monkeypatch.setenv("VLLM_UA_3D_MAXQ", "8")
    monkeypatch.setenv("VLLM_UA_3D_SPLIT_WINDOW", "1")
    t = _case(c, ctx, ql, 32, seed=c * 1000 + ctx % 97)
    ref = _fp32_reference(t, ql, ctx, c)
    whole = _units_off(_run(t, ql, ctx, c, splits=0), ref)
    split = _units_off(_run(t, ql, ctx, c, splits=64), ref)
    assert whole < 2.0, whole
    assert split < 2.0, split


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
def test_window_split_covers_the_last_tokens_whole_window(monkeypatch):
    """A lone last query token whose window is exactly the segment count of
    tiles: the segment arithmetic of the sequence would have retired its last
    segment (64 x 32 keys at a 64000-token context), dropping the token's own
    tile; with the window partition every segment is written and read."""
    monkeypatch.setenv("VLLM_UA_3D_MAXQ", "8")
    monkeypatch.setenv("VLLM_UA_3D_SPLIT_WINDOW", "1")
    t = _case(1, 64000, 7, 32, seed=7)
    ref = _fp32_reference(t, 7, 64000, 1)
    got = _run(t, 7, 64000, 1, splits=64)
    last = _units_off(got[6:7], ref[6:7])
    assert last < 2.0, last


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
def test_window_split_off_keeps_the_sequence_partition(monkeypatch):
    """Without the switch the segments keep counting from position 0: at a long
    context the window sits in segments the sequence arithmetic maps onto it,
    and the result is the un-split kernel's bit for bit."""
    monkeypatch.setenv("VLLM_UA_3D_MAXQ", "8")
    monkeypatch.delenv("VLLM_UA_3D_SPLIT_WINDOW", raising=False)
    t = _case(1, 198016, 4, 32, seed=5)
    ref = _run(t, 4, 198016, 1, splits=0)
    got = _run(t, 4, 198016, 1, splits=64)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
