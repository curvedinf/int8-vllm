# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``q4_gs32_zpf16``: Meta's ``fractional_q4`` K/V cache for Muse Glimmer 1.5.

The write kernel must reproduce ``fractional_q4_qdq`` bit for bit (codes,
FP16 scale and FP16 offset), and the attention kernel must attend over the
reference's cached values.
"""

import pytest
import torch

from vllm.model_executor.layers.quantization.fractional_q4 import reference as ref

try:
    import triton  # noqa: F401
except ImportError:
    pytest.skip("triton not available", allow_module_level=True)

HEAD = 128
GROUP = 32


def _reference_parts(x: torch.Tensor):
    """``fractional_q4_qdq`` taken apart: codes, FP16 scale, FP16 offset."""
    rows = x.float().unflatten(-1, (x.shape[-1] // GROUP, GROUP))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2**-24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    codes = torch.round(rows / scale.float() - offset.float()).clamp(0, 15)
    return codes, scale, offset


def _unpack_cache(codes: torch.Tensor, scales: torch.Tensor, offsets: torch.Tensor):
    """[..., 64] uint8 + [..., 4] FP16 -> [..., 128] BF16."""
    q = (
        torch.stack([(codes & 0x0F).long(), (codes >> 4).long()], dim=-1)
        .flatten(-2)
        .float()
    )
    return (
        (
            (q.unflatten(-1, (-1, GROUP)) + offsets.float().unsqueeze(-1))
            * scales.float().unsqueeze(-1)
        )
        .flatten(-2)
        .bfloat16()
    )


def _make_cache(num_blocks, num_kv_heads, block_size, device):
    return torch.zeros(
        (num_blocks, num_kv_heads, block_size, 160), dtype=torch.uint8, device=device
    )


def test_row_bytes():
    from vllm.v1.attention.ops.q4_gs32_zpf16 import cache_views, row_bytes

    assert row_bytes(HEAD) == 80
    cache = _make_cache(3, 2, 16, "cpu")
    views = cache_views(cache, HEAD)
    assert [tuple(v.shape) for v in views] == [
        (3, 16, 2, 64),
        (3, 16, 2, 4),
        (3, 16, 2, 4),
        (3, 16, 2, 64),
        (3, 16, 2, 4),
        (3, 16, 2, 4),
    ]
    # The layout per (head, slot): K codes, K scales, K offsets, then V.
    cache[1, 1, 5, 0] = 0x21
    cache[1, 1, 5, 64:66] = torch.tensor([0x00, 0x3C], dtype=torch.uint8)  # fp16 1.0
    cache[1, 1, 5, 72:74] = torch.tensor([0x00, 0xC0], dtype=torch.uint8)  # fp16 -2.0
    k_codes, k_scales, _, v_codes, _, _ = views
    assert k_codes[1, 5, 1, 0].item() == 0x21
    assert k_scales[1, 5, 1, 0].item() == 1.0
    assert views[2][1, 5, 1, 0].item() == -2.0
    assert v_codes[1, 5, 1].abs().sum().item() == 0


def _write_and_compare(device, num_tokens, block_size, seed):
    from vllm.v1.attention.ops.q4_gs32_zpf16 import (
        cache_views,
        reshape_and_cache_q4_gs32,
    )

    g = torch.Generator(device="cpu").manual_seed(seed)
    num_kv_heads = 2
    key = (
        (torch.randn(num_tokens, num_kv_heads, HEAD, generator=g) * 3)
        .bfloat16()
        .to(device)
    )
    value = (
        (torch.randn(num_tokens, num_kv_heads, HEAD, generator=g) * 3)
        .bfloat16()
        .to(device)
    )
    # A constant group and a group with a huge outlier exercise the
    # span == 0 and scale floor paths.
    key[0, 0, :GROUP] = 2.5
    key[1, 1, GROUP : 2 * GROUP] = 0.0
    value[2, 0, 64:96] = 1e-9
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    cache = _make_cache(num_blocks, num_kv_heads, block_size, device)
    views = cache_views(cache, HEAD)
    # Scatter tokens over non-contiguous slots, with one padding slot (-1).
    perm = torch.randperm(num_blocks * block_size - 1, generator=g)[:num_tokens] + 1
    slot_mapping = perm.to(device)
    slot_mapping[-1] = -1
    reshape_and_cache_q4_gs32(key, value, *views, slot_mapping)
    torch.cuda.synchronize()

    valid = perm[:-1].to(device)
    blk, sin = valid // block_size, valid % block_size
    got_k = _unpack_cache(views[0][blk, sin], views[1][blk, sin], views[2][blk, sin])
    got_v = _unpack_cache(views[3][blk, sin], views[4][blk, sin], views[5][blk, sin])
    want_k, want_v = key[:-1], value[:-1]
    assert torch.equal(
        got_k.view(torch.uint16),
        ref.fractional_q4_qdq(want_k, GROUP).view(torch.uint16),
    )
    assert torch.equal(
        got_v.view(torch.uint16),
        ref.fractional_q4_qdq(want_v, GROUP).view(torch.uint16),
    )
    # The stored parts themselves are the reference parts.
    for codes, scales, offsets, want in (
        (views[0], views[1], views[2], want_k),
        (views[3], views[4], views[5], want_v),
    ):
        c, s, o = _reference_parts(want.cpu())
        c = c.flatten(-2)
        packed = (
            c[..., 0::2].to(torch.uint8) | (c[..., 1::2].to(torch.uint8) << 4)
        ).to(device)
        assert torch.equal(codes[blk, sin].cpu(), packed.cpu())
        assert torch.equal(
            scales[blk, sin].view(torch.int16).cpu(), s.squeeze(-1).view(torch.int16)
        )
        assert torch.equal(
            offsets[blk, sin].view(torch.int16).cpu(), o.squeeze(-1).view(torch.int16)
        )
    # The padding slot wrote nothing.
    assert cache.reshape(-1, 160)[0].abs().sum().item() == 0


@pytest.mark.parametrize("use_3d", [False, True])
@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_attention_matches_reference_at_the_recipes_page_sizes(use_3d, block_size):
    """Decode and prefill shapes at the page sizes the recipes run: 64 on one
    card, 128 at TP4 with the DFlash-2 draft (its sliding-window layers share
    the pool at 16 and 32)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    worst = _attention_case(
        "cuda", [300, 1025, 4096], [1, 16, 1], 16, block_size, use_3d, 2
    )
    assert worst < 2**-6, worst


@pytest.mark.parametrize("blockm", [None, 64, 128])
def test_rows_per_program_levers_stay_within_the_reference_bound(monkeypatch, blockm):
    """The launch levers: ``VLLM_UA_PREFILL_BLOCKM`` gives a prefill chunk
    (q_len > 64) more rows per program (128 rows is 3.3x faster: the generic
    16 rows are two query tokens at GQA 8:1, so every K/V tile is
    dequantized once per query pair), ``VLLM_Q4_VERIFY_BLOCKM`` a verify
    batch. Odd and partial lengths included."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    for name in ("VLLM_UA_PREFILL_BLOCKM", "VLLM_Q4_VERIFY_BLOCKM"):
        monkeypatch.delenv(name, raising=False)
    if blockm is not None:
        monkeypatch.setenv("VLLM_UA_PREFILL_BLOCKM", str(blockm))
        monkeypatch.setenv("VLLM_Q4_VERIFY_BLOCKM", str(blockm))
    # prefill: q_len == seq_len, partial and odd tiles at page 128
    worst = _attention_case(
        "cuda",
        [1, 17, 129, 200, 1025, 4096],
        [1, 17, 129, 200, 1025, 4096],
        16,
        128,
        False,
        3,
    )
    assert worst < 2**-6, worst
    # verify batches: q_len 16 over short and long contexts
    worst = _attention_case(
        "cuda", [33, 300, 77, 4096], [16, 16, 1, 16], 16, 128, True, 4
    )
    assert worst < 2**-6, worst


@pytest.mark.parametrize("kernel", ["tiled", "v1"])
@pytest.mark.parametrize("tile", [None, "32", "64", "128"])
def test_attention_kernel_choice_stays_within_the_reference_bound(
    monkeypatch, kernel, tile
):
    """``VLLM_Q4_ATTN_KERNEL`` selects the implementation: ``tiled`` (the
    default; tile-shaped loads, one-fma dequantization, no mask on fully
    visible tiles) or ``v1`` (the first kernel). Both stay within the
    reference bound at every tile ``VLLM_Q4_ATTN_TILE`` allows."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setenv("VLLM_Q4_ATTN_KERNEL", kernel)
    if tile is None:
        monkeypatch.delenv("VLLM_Q4_ATTN_TILE", raising=False)
    else:
        monkeypatch.setenv("VLLM_Q4_ATTN_TILE", tile)
    worst = _attention_case(
        "cuda", [1, 17, 200, 33, 1025], [1, 17, 200, 33, 4], 16, 128, True, 5
    )
    assert worst < 2**-6, worst
    worst = _attention_case("cuda", [129, 4096], [129, 1024], 16, 128, False, 6)
    assert worst < 2**-6, worst


def test_tiled_kernel_agrees_with_the_first_kernel_to_one_bf16_unit(monkeypatch):
    """The two kernels attend over the same bf16 K/V; at the default tile only
    the order of the softmax normalizer's sum differs, so an output either is
    the same BF16 value or its neighbour."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    outs = []
    for kernel in ("v1", "tiled"):
        monkeypatch.setenv("VLLM_Q4_ATTN_KERNEL", kernel)
        monkeypatch.delenv("VLLM_Q4_ATTN_TILE", raising=False)
        outs.append(
            _capture("cuda", [1, 300, 4096, 77], [1, 4, 1, 16], 16, 128, True, 8)
        )
    a, b = outs
    differing = a != b
    assert differing.any()  # the sum order does differ; this pins how much
    assert differing.sum().item() < a.numel() // 1000
    x, y = a[differing], b[differing]
    assert (torch.nextafter(x, y) == y).all() and (torch.nextafter(y, x) == x).all()


@pytest.mark.parametrize("block_size", [16, 32])
def test_write_kernel_is_fractional_q4_qdq(block_size):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    _write_and_compare("cuda", 300, block_size, 0)


def _capture(device, seq_lens, q_lens, num_heads, block_size, use_3d, seed):
    """The attention kernel's output for a case (see ``_attention_case``)."""
    from vllm.v1.attention.ops.q4_gs32_zpf16 import (
        cache_views,
        reshape_and_cache_q4_gs32,
        unified_attention_q4_gs32,
    )

    g = torch.Generator(device="cpu").manual_seed(seed)
    num_kv_heads = 2
    total_kv, total_q = sum(seq_lens), sum(q_lens)
    key = (
        (torch.randn(total_kv, num_kv_heads, HEAD, generator=g) * 2)
        .bfloat16()
        .to(device)
    )
    value = (
        (torch.randn(total_kv, num_kv_heads, HEAD, generator=g) * 2)
        .bfloat16()
        .to(device)
    )
    cache = _make_cache(
        total_kv // block_size + len(seq_lens) + 2, num_kv_heads, block_size, device
    )
    views = cache_views(cache, HEAD)
    slot_mapping, block_table, starts = [], [], []
    slot = 0
    for n in seq_lens:
        nblocks = (n + block_size - 1) // block_size
        first = slot // block_size
        block_table.append(list(range(first, first + nblocks)))
        starts.append(slot)
        slot_mapping.extend(range(slot, slot + n))
        slot += nblocks * block_size
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device=device)
    max_blocks = max(len(b) for b in block_table)
    block_table = torch.tensor(
        [b + [0] * (max_blocks - len(b)) for b in block_table],
        dtype=torch.int32,
        device=device,
    )
    reshape_and_cache_q4_gs32(key, value, *views, slot_mapping)
    q = torch.randn(total_q, num_heads, HEAD, generator=g).bfloat16().to(device)
    out = torch.empty_like(q)
    cu = torch.tensor(
        [0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=device
    )
    seqused = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    splits = 8
    unified_attention_q4_gs32(
        q,
        *views,
        out,
        cu_seqlens_q=cu,
        max_seqlen_q=max(q_lens),
        seqused_k=seqused,
        softmax_scale=HEAD**-0.5,
        block_table=block_table,
        seq_threshold_3D=256,
        num_par_softmax_segments=splits,
        softmax_segm_output=torch.empty(
            (total_q, num_heads, splits, HEAD), dtype=torch.float32, device=device
        ),
        softmax_segm_max=torch.empty(
            (total_q, num_heads, splits), dtype=torch.float32, device=device
        ),
        softmax_segm_expsum=torch.empty(
            (total_q, num_heads, splits), dtype=torch.float32, device=device
        ),
    )
    torch.cuda.synchronize()
    return out.clone()


def _attention_case(device, seq_lens, q_lens, num_heads, block_size, use_3d, seed):
    from vllm.v1.attention.ops.q4_gs32_zpf16 import (
        cache_views,
        unified_attention_q4_gs32,
    )

    g = torch.Generator(device="cpu").manual_seed(seed)
    num_kv_heads = 2
    per_kv = num_heads // num_kv_heads
    total_kv = sum(seq_lens)
    total_q = sum(q_lens)
    key = (
        (torch.randn(total_kv, num_kv_heads, HEAD, generator=g) * 2)
        .bfloat16()
        .to(device)
    )
    value = (
        (torch.randn(total_kv, num_kv_heads, HEAD, generator=g) * 2)
        .bfloat16()
        .to(device)
    )
    num_blocks = (total_kv + block_size - 1) // block_size + len(seq_lens)
    cache = _make_cache(num_blocks, num_kv_heads, block_size, device)
    views = cache_views(cache, HEAD)
    # Each sequence gets its own contiguous run of slots.
    slot_mapping, block_table, starts = [], [], []
    slot = 0
    for n in seq_lens:
        nblocks = (n + block_size - 1) // block_size
        first = slot // block_size
        block_table.append(list(range(first, first + nblocks)))
        starts.append(slot)
        slot_mapping.extend(range(slot, slot + n))
        slot += nblocks * block_size
    assert slot <= num_blocks * block_size
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device=device)
    max_blocks = max(len(b) for b in block_table)
    block_table = torch.tensor(
        [b + [0] * (max_blocks - len(b)) for b in block_table],
        dtype=torch.int32,
        device=device,
    )
    from vllm.v1.attention.ops.q4_gs32_zpf16 import reshape_and_cache_q4_gs32

    reshape_and_cache_q4_gs32(key, value, *views, slot_mapping)
    torch.cuda.synchronize()

    q = (torch.randn(total_q, num_heads, HEAD, generator=g)).bfloat16().to(device)
    out = torch.empty_like(q)
    cu = torch.tensor(
        [0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=device
    )
    seqused = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    segm_kw = {}
    if use_3d:
        splits = 8
        segm_kw = dict(
            seq_threshold_3D=256,
            num_par_softmax_segments=splits,
            softmax_segm_output=torch.empty(
                (total_q, num_heads, splits, HEAD), dtype=torch.float32, device=device
            ),
            softmax_segm_max=torch.empty(
                (total_q, num_heads, splits), dtype=torch.float32, device=device
            ),
            softmax_segm_expsum=torch.empty(
                (total_q, num_heads, splits), dtype=torch.float32, device=device
            ),
        )
    unified_attention_q4_gs32(
        q,
        *views,
        out,
        cu_seqlens_q=cu,
        max_seqlen_q=max(q_lens),
        seqused_k=seqused,
        softmax_scale=HEAD**-0.5,
        block_table=block_table,
        **segm_kw,
    )
    torch.cuda.synchronize()

    # Reference: attend over the dequantized cache values, as Meta's
    # in-graph cache does (BF16 qdq stored, SDPA reads BF16).
    scale = HEAD**-0.5
    qo = 0
    worst = 0.0
    for i, (n, ql) in enumerate(zip(seq_lens, q_lens)):
        s0 = starts[i]
        k = torch.stack(
            [
                _unpack_cache(
                    views[0][s // block_size, s % block_size],
                    views[1][s // block_size, s % block_size],
                    views[2][s // block_size, s % block_size],
                )
                for s in range(s0, s0 + n)
            ]
        )
        v = torch.stack(
            [
                _unpack_cache(
                    views[3][s // block_size, s % block_size],
                    views[4][s // block_size, s % block_size],
                    views[5][s // block_size, s % block_size],
                )
                for s in range(s0, s0 + n)
            ]
        )
        context = n - ql
        qi = q[qo : qo + ql].transpose(0, 1).float()  # [H, ql, D]
        # Expand KV heads to query heads.
        ki = k.repeat_interleave(per_kv, 1).transpose(0, 1).float()
        vi = v.repeat_interleave(per_kv, 1).transpose(0, 1).float()
        s = torch.bmm(qi, ki.transpose(1, 2)) * scale
        pos = torch.arange(context, context + ql, device=device)
        kvpos = torch.arange(n, device=device)
        mask = kvpos[None, :] <= pos[:, None]
        s = s.masked_fill(~mask[None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        o = torch.bmm(p, vi).transpose(0, 1)  # [ql, H, D]
        got = out[qo : qo + ql].float()
        # bf16 P @ bf16 V in the kernel vs fp32 here: allow a bf16 P rounding.
        worst = max(worst, ((got - o).abs().max() / o.abs().max()).item())
        qo += ql
    return worst


@pytest.mark.parametrize("use_3d", [False, True])
def test_attention_matches_reference(use_3d):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # Prefill (q_len == seq_len) and decode (q_len 1 and 16) shapes.
    worst = _attention_case(
        "cuda", [1, 17, 200, 33], [1, 17, 200, 33], 8, 16, use_3d, 1
    )
    assert worst < 2**-6, worst
    worst = _attention_case(
        "cuda", [300, 77, 16, 1025], [1, 16, 1, 16], 16, 32, use_3d, 2
    )
    assert worst < 2**-6, worst
