# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="AMD Qwen4 backend"
)


@pytest.mark.parametrize("rows", [1, 17, 513])
def test_g128_sparse_attention(rows):
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.amd.qsa import g128_cache_views
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        reshape_and_cache_g8,
    )

    torch.manual_seed(7)
    device = "cuda"
    dtype = torch.float16
    d, heads, block = 256, 2, 16
    cache = torch.zeros((6, heads, block, 544), device=device, dtype=torch.int8)
    k, v, ks, vs = g128_cache_views(cache, d)
    table = torch.tensor([[4, 2], [3, 1]], dtype=torch.int32, device=device)
    slots = (
        table.flatten().long()[:, None] * block + torch.arange(block, device=device)
    ).flatten()
    keys, values = torch.randn((2, len(slots), heads, d), device=device, dtype=dtype)
    keys[..., 128:] *= 4
    values[..., :128] *= 0.25
    reshape_and_cache_g8(keys, values, k, v, ks, vs, slots, group=128)
    query = torch.randn((rows, 4 * heads, d), device=device, dtype=dtype)
    req = torch.arange(rows, dtype=torch.int32, device=device) % 2
    indices = (
        torch.tensor([0, 15, 17, 29, -1], dtype=torch.int32, device=device)
        .expand(rows, -1)
        .contiguous()
    )
    got = qsa_sparse_paged_attention(query, k, v, indices, table, req, scales=(ks, vs))
    selected = indices[:, :-1].long()
    phys = table[req[:, None], selected // block].long()
    offset = selected % block

    def unpack(data, scales):
        grid = data[phys, offset].float().unflatten(-1, (2, 128))
        return (
            (grid * scales[phys, offset].float().unsqueeze(-1))
            .flatten(-2)
            .half()
            .float()
        )

    key_ref = unpack(k, ks).repeat_interleave(4, dim=2)
    value_ref = unpack(v, vs).repeat_interleave(4, dim=2)
    weights = torch.einsum("rhd,rthd->rht", query.float(), key_ref) * d**-0.5
    reference = torch.einsum("rht,rthd->rhd", weights.softmax(-1), value_ref)
    torch.testing.assert_close(got.float(), reference, atol=0.004, rtol=0.003)


def test_int8_ple_resident_and_pinned():
    from types import SimpleNamespace

    from scripts.ptqr_qwen4_engram import pack, row_grid
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEInt8RowEmbeddingMethod,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    generator = torch.Generator().manual_seed(91)
    weights = torch.randn(12, 128, generator=generator).bfloat16()
    weights[0].zero_()
    weights[1] *= 0.001
    weights[-1] *= 100
    packed = pack(*row_grid(weights.float().cuda())).cpu()
    assert packed.shape == (len(weights), 130)
    # Use the stored scale directly for an independent affine reference.
    ref = packed[:, :128].view(torch.int8).float() * packed[:, 128:].view(torch.float16)
    torch.testing.assert_close(ref, weights.float(), atol=2.0, rtol=0.015)
    assert (ref - weights.float()).norm() / weights.float().norm() < 0.01
    method = Qwen4ExpPLEInt8RowEmbeddingMethod()
    layer = SimpleNamespace(weight=packed.cuda(), params_dtype=torch.float16)
    ids = torch.tensor([[11, 0, 7], [1, 7, 3]], device="cuda")
    torch.testing.assert_close(
        method.embedding(layer, ids).cpu(), ref.half()[ids.cpu()]
    )

    # This vocabulary shard covers global IDs [4, 16). Nonowners supply zeros.
    pinned = packed.pin_memory()
    layer._uva_weight = get_accelerator_view_from_cpu_tensor(pinned)
    layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=4, org_vocab_end_index=16
    )
    global_ids = torch.tensor([3, 4, 5, 11, 15, 16, 11], device="cuda")
    output = torch.empty((len(global_ids), 128), dtype=torch.float16, device="cuda")
    method.lookup_from_pinned(layer, global_ids, output)
    expected = ref.half()[[0, 0, 1, 7, 11, 0, 7]]
    torch.testing.assert_close(output.cpu(), expected)


def test_trained_vision_patch_and_position_grids(dist_init):
    from types import SimpleNamespace

    from torch.nn import functional as F

    from scripts.ptqr_train_target import act_quant_fake
    from vllm.model_executor.layers.quantization.hy4_neuqi import HY4NeUQIConfig
    from vllm.models.qwen4_exp.amd.vision import (
        Qwen4Int8PatchEmbed,
        Qwen4Int8VisionPositions,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    config = SimpleNamespace(
        patch_size=8, temporal_patch_size=2, in_channels=3, hidden_size=16
    )
    prefix = "visual.patch_embed"
    quant = HY4NeUQIConfig({prefix + ".proj": 8})
    with set_default_torch_dtype(torch.float16), torch.device("cuda"):
        patch = Qwen4Int8PatchEmbed(config, quant, prefix)
        positions = Qwen4Int8VisionPositions(16, 384)
    gen = torch.Generator(device="cuda").manual_seed(317)
    codes = torch.randint(
        -127, 128, (16, 384), generator=gen, device="cuda", dtype=torch.int8
    )
    scales = (torch.rand((16, 3), generator=gen, device="cuda") * 0.002 + 0.0001).half()
    pixels = torch.randn(21, 384, generator=gen, device="cuda").half()
    with torch.no_grad():
        patch.proj.weight.copy_(codes)
        patch.proj.weight_scale.copy_(scales)
        patch.proj.bias.copy_(torch.randn(16, generator=gen, device="cuda").half())
        positions.codes.copy_(codes)
        positions.scales.copy_(scales[:, :1])
        patch.proj.quant_method.process_weights_after_loading(patch.proj)
        got = patch(pixels)
        w = (
            codes.float().unflatten(-1, (3, 128)) * scales.float().unsqueeze(-1)
        ).reshape(16, 3, 2, 8, 8)
        patches = act_quant_fake(pixels.float(), group_size=128).reshape(-1, 3, 2, 8, 8)
        ref = F.conv3d(patches, w, patch.proj.bias.float(), stride=(2, 8, 8))
    torch.testing.assert_close(got.float(), ref.flatten(1), atol=0.003, rtol=0.002)
    torch.testing.assert_close(
        positions.weight, (codes.float() * scales[:, :1].float()).half(), rtol=0, atol=0
    )


def test_interleaved_draft_pages():
    from tests.v1.attention.utils import dense_kv_cache_views
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedG128AttentionBackend,
    )
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheLayout, KVQuantMode

    backend = RocmAiterUnifiedG128AttentionBackend
    assert get_supported_kv_cache_layouts((QSAStateBackend, backend)) == [
        KVCacheLayout.BLHNC
    ]
    heads, dim, block = 2, 128, 16
    spec = backend.customize_spec(
        FullAttentionSpec(
            block_size=block,
            num_kv_heads=heads,
            head_size=dim,
            dtype=torch.int8,
            kv_quant_mode=KVQuantMode.INT8_BLOCK_G128,
        )
    )
    raw = torch.full(
        (4 * 2 * spec.page_size_bytes,), 77, device="cuda", dtype=torch.int8
    )
    layers = dense_kv_cache_views(raw, spec, 4, 2, KVCacheLayout.BLHNC)
    pages = raw.view(4, -1)
    order = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    slots = (
        block * order[:, None].long() + torch.arange(block, device="cuda")
    ).flatten()
    gen = torch.Generator(device="cuda").manual_seed(207)
    histories = []
    for cache in layers:
        impl = backend.get_impl_cls()(
            heads, dim, dim**-0.5, heads, None, None, "int8_block_g128"
        )
        key, value = torch.randn(
            (2, 32, heads, dim), device="cuda", generator=gen, dtype=torch.bfloat16
        )
        impl.do_kv_cache_update(None, key, value, cache, slots)
        histories.append((impl, key, value))

    assert torch.all(pages[2] == 77)
    # A host block transfer must preserve every layer's data and inline scales.
    saved = pages[3].cpu()
    pages[3].zero_()
    pages[3].copy_(saved)
    for causal, (impl, key, value) in zip((True, False), histories):
        q = torch.randn((4, heads, dim), device="cuda", generator=gen, dtype=key.dtype)
        out = torch.empty_like(q)
        unified_attention(
            q=q,
            k=impl._k_data_cache,
            v=impl._v_data_cache,
            out=out,
            cu_seqlens_q=torch.tensor([0, 4], device="cuda", dtype=torch.int32),
            max_seqlen_q=4,
            seqused_k=torch.tensor([32], device="cuda", dtype=torch.int32),
            max_seqlen_k=32,
            softmax_scale=dim**-0.5,
            causal=causal,
            window_size=(-1, -1),
            block_table=order[None],
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            kv_quant_mode=spec.kv_quant_mode,
            g8_k_scale=impl._g8_k,
            g8_v_scale=impl._g8_v,
        )
        scores = torch.einsum("qhd,khd->hqk", q.float(), key.float()) * dim**-0.5
        if causal:
            scores.masked_fill_(
                torch.ones_like(scores, dtype=torch.bool).triu(29), -torch.inf
            )
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), value.float())
        torch.testing.assert_close(out.float(), ref, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_mtp_mixer_uses_model_dtype(dtype, dist_init, monkeypatch):
    from copy import copy
    from types import SimpleNamespace

    from vllm.config import get_current_vllm_config
    from vllm.models.qwen4_exp.amd import mtp
    from vllm.utils.torch_utils import set_default_torch_dtype

    active = get_current_vllm_config()
    text = SimpleNamespace(
        vocab_size=64,
        num_hidden_layers=2,
        mtp_num_hidden_layers=1,
        hidden_size=64,
        hc_count=4,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
    )
    config = copy(active)
    config.model_config = SimpleNamespace(hf_text_config=text, dtype=dtype)
    monkeypatch.setattr(mtp, "_make_draft_vllm_config", lambda *_: active)
    monkeypatch.setattr(
        mtp, "Qwen4ExpDecoderLayer", lambda *a, **kw: torch.nn.Identity()
    )
    with set_default_torch_dtype(dtype), torch.device("cuda"):
        model = mtp.Qwen4ExpMultiTokenPredictor(vllm_config=config)
    mixer = model.hyper_connection_mixer
    assert all(weight.dtype == dtype for weight in mixer.parameters())
    with torch.no_grad():
        for weight in mixer.parameters():
            weight.zero_()
        hidden = torch.randn(3, 256, dtype=dtype, device="cuda")
        update = torch.randn(3, 64, dtype=dtype, device="cuda")
        injection = torch.ones(3, 4, dtype=dtype, device="cuda")
        _, mixed, _ = mixer.combine_and_mix(hidden, update, injection)
    assert (
        mixed.shape == update.shape and mixed.dtype == dtype and mixed.isfinite().all()
    )


@pytest.mark.parametrize(("n_spec", "block", "ring"), [(3, 1072, 8), (7, 1104, 16)])
def test_qsa_side_caches_use_final_hybrid_page_size(n_spec, block, ring, monkeypatch):
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.common import qsa_cache
    from vllm.models.qwen4_exp.common.qsa_cache import (
        QSACompressedKeyCache,
        QSAKeyStateCache,
    )

    # The drafter is constructed before fp32 state alignment resizes the pages.
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block),
        compilation_config=SimpleNamespace(static_forward_context={}),
        num_speculative_tokens=n_spec,
    )
    args = dict(
        head_size=128,
        dtype=torch.bfloat16,
        cache_config=SimpleNamespace(block_size=16),
        vllm_config=config,
        compress_ratio=4,
    )
    compressed = QSACompressedKeyCache(prefix="mtp.indexer.compressed", **args)
    raw = QSAKeyStateCache(prefix="mtp.indexer.raw", **args)
    monkeypatch.setattr(qsa_cache, "get_current_vllm_config_or_none", lambda: config)
    backend = raw.get_attn_backend()
    assert backend.get_supported_kernel_block_sizes()[0].base == ring
    spec = compressed.get_kv_cache_spec(config)
    assert backend.get_supported_kernel_block_sizes(spec)[0].base == 1
    assert spec.block_size == block and spec.num_states == block // 4
    assert raw.get_kv_cache_spec(config).block_size == ring
    config.cache_config.block_size = 20
    with pytest.raises(AssertionError, match="must divide"):
        raw.get_kv_cache_spec(config)


def test_qsa_stable_causal_order_at_native_cache_width():
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 wide-cache selection")

    groups, block_size, budget, ratio = 780, 16, 2048, 4
    k = budget // ratio
    device = "cuda"
    positions = torch.tensor(
        [0, 3, 174, 2046, 2047, 2051, 2056, 3109],
        dtype=torch.int32,
        device=device,
    )
    cache = torch.zeros((49, block_size, 1, 128), dtype=torch.float16, device=device)
    # Repeated quantized features force ties across the selection boundary.
    scores = (torch.arange(groups, device=device) * 11) % 17
    cache.view(-1, 128)[:groups, 0] = scores
    queries = torch.zeros((len(positions), 1, 128), dtype=cache.dtype, device=device)
    queries[..., 0] = 1
    queries[1::2].zero_()
    requests = torch.zeros_like(positions)
    lengths = torch.tensor([groups * ratio], dtype=torch.int32, device=device)
    expected = torch.full((len(positions), budget + ratio - 1), -1, dtype=torch.int32)
    for row, position in enumerate(positions.tolist()):
        complete, tail = divmod(position + 1, ratio)
        values = scores[:complete].cpu() if row % 2 == 0 else torch.zeros(complete)
        chosen = values.argsort(descending=True, stable=True)[:k].sort().values
        tokens = (chosen[:, None] * ratio + torch.arange(ratio)).flatten()
        tokens = torch.cat((tokens, complete * ratio + torch.arange(tail)))
        expected[row, : len(tokens)] = tokens
    for pages in (49, 16384):
        # The same live groups can sit behind either a small or a native
        # million-token page table. Physical capacity must not affect QSA.
        table = torch.zeros((1, pages), dtype=torch.int32, device=device)
        table[0, :49] = torch.arange(49, dtype=torch.int32, device=device)
        for bound in (None, groups * ratio, 1048576):
            selected = qsa_select_paged_tokens(
                queries,
                cache,
                table,
                requests,
                positions,
                lengths,
                budget,
                ratio,
                max_seq_len=bound,
            )
            assert torch.equal(selected.cpu(), expected)


def test_qsa_batch_bound_preserves_holes_and_invalid_rows():
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 stable selection")
    device = "cuda"
    cache = torch.zeros((2, 4, 1, 128), dtype=torch.float16, device=device)
    queries = torch.zeros((4, 4, 128), dtype=cache.dtype, device=device)
    table = torch.full((2, 256), -1, dtype=torch.int32, device=device)
    table[0, 0], table[0, 2] = 0, 1

    def meta(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    args = (queries, cache, table, meta([0, 1, -1, 2]), meta([48, 0, 0, 0]))
    lengths = meta([49, 0])
    expected = torch.full((4, 67), -1, dtype=torch.int32)
    expected[0, :32] = torch.cat((torch.arange(16), torch.arange(32, 48)))
    expected[0, 48] = 48
    for bound in (None, 49):
        actual = qsa_select_paged_tokens(*args, lengths, 64, 4, max_seq_len=bound)
        assert torch.equal(actual.cpu(), expected)
    empty = qsa_select_paged_tokens(*args, meta([0, 0]), 64, 4, max_seq_len=0)
    assert (empty == -1).all()


def test_short_prefill_selector_compacts_missing_groups():
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 short QSA prefill")
    d = "cuda"
    q = torch.randn(4, 4, 128, device=d, dtype=torch.float16)
    k = torch.randn(2, 16, 1, 128, device=d, dtype=q.dtype)
    table = torch.tensor([[1, 77, -1, 77, 0, 77]], device=d, dtype=torch.int32)[:, ::2]
    positions = torch.tensor([24, 127, 168, -1], device=d, dtype=torch.int32)
    requests = torch.tensor([0, 0, 0, -1], device=d, dtype=torch.int32)
    lengths = torch.tensor([169], device=d, dtype=torch.int32)
    args = (q, k, table, requests, positions, lengths, 2048, 4)
    reference = qsa_select_paged_tokens(*args)
    shortcut = qsa_select_paged_tokens(*args, max_seq_len=169)
    assert torch.equal(shortcut, reference)


def test_short_prefill_aiter_hybrid_page_crossing():
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_aiter_prefill
    from vllm.models.qwen4_exp.amd.qsa import g128_cache_views
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 grouped INT8 prefill")
    d, page, heads, dim = "cuda", 1104, 4, 256
    torch.manual_seed(71659)
    cache = torch.zeros(6, 1, page, 544, device=d, dtype=torch.int8)
    k, v, ks, vs = g128_cache_views(cache, dim)
    k.random_(-64, 65)
    v.random_(-64, 65)
    ks.uniform_(.004, .025)
    vs.uniform_(.004, .025)
    q = torch.randn(189, heads, dim, device=d, dtype=torch.float16)
    out = torch.empty_like(q)
    table = torch.tensor([[4, 1], [5, 2]], device=d, dtype=torch.int32)
    offsets = torch.tensor([0, 65, 189], device=d, dtype=torch.int32)
    lengths = torch.tensor([1122, 1195], device=d, dtype=torch.int32)
    qsa_aiter_prefill(
        q, k, v, ks, vs, table, offsets, lengths, 124, 1195, out, dim**-.5,
    )
    for row in (0, 45, 46, 47, 64, 65, 97, 98, 188):
        req = int(row >= 65)
        length = int(lengths[req] - offsets[req + 1]) + row + 1
        token = torch.arange(length, device=d)
        pages, slots = table[req, token // page].long(), token % page
        key = k[pages, slots, 0].float() * ks[pages, slots, 0].float().repeat_interleave(128, -1)
        val = v[pages, slots, 0].float() * vs[pages, slots, 0].float().repeat_interleave(128, -1)
        expected = torch.softmax(q[row].float() @ key.T * dim**-.5, -1) @ val
        torch.testing.assert_close(out[row].float(), expected, atol=.004, rtol=.01)


def test_qsa_million_token_logical_block_indices():
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 wide-cache selection")

    ratio, block_size, budget, pages = 4, 16, 2048, 16384
    context = pages * block_size * ratio
    position = context - 2
    device = "cuda"
    table = torch.zeros((1, pages), dtype=torch.int32, device=device)
    table[:, -2:] = 1
    cache = torch.zeros((2, block_size, 1, 128), dtype=torch.float16, device=device)
    cache[1, :, :, 0] = 1
    query = torch.zeros((1, 1, 128), dtype=cache.dtype, device=device)
    query[..., 0] = 1

    def meta(value):
        return torch.tensor([value], dtype=torch.int32, device=device)

    result = qsa_select_paged_tokens(
        query, cache, table, meta(0), meta(position), meta(context), budget, ratio
    )
    # Two late physical pages have higher scores than the rest of the
    # million-token prefix. All earlier ties must retain the lowest indices.
    complete, tail = divmod(position + 1, ratio)
    high = torch.arange((pages - 2) * block_size, complete)
    chosen = torch.cat((torch.arange(budget // ratio - len(high)), high))
    expected = torch.cat(
        (
            (chosen[:, None] * ratio + torch.arange(ratio)).flatten(),
            complete * ratio + torch.arange(tail),
        )
    )
    assert torch.equal(result[0].cpu(), expected.to(torch.int32))


def test_qsa_partitioned_topk_reads_only_visible_keys():
    from vllm.models.qwen4_exp.amd.ops.qsa import _select_visible_qsa_blocks
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 length-aware selection")
    rows, width, k = 8, 65537, 512
    lengths = [0, 1, 511, 512, 513, 16383, 32771, width]
    col = torch.arange(width, device="cuda", dtype=torch.int64)
    scores = ((col * 13 + col // 29) % 97) << 32
    keys = (scores | (0x7FFFFFFF - col)).repeat(rows, 1)
    keys[:, 3::17] = -1
    # Make all out-of-bounds keys attractive to detect any padded read.
    for row, n in enumerate(lengths):
        keys[row, n:] = torch.iinfo(keys.dtype).max
    actual = torch.empty((rows, k), device="cuda", dtype=torch.int32)
    _select_visible_qsa_blocks(
        keys, torch.tensor(lengths, dtype=torch.int32, device="cuda"), actual
    )
    expected = torch.full((rows, k), -1, dtype=torch.int32)
    for row, n in enumerate(lengths):
        visible = keys[row, :n].cpu()
        valid = torch.where(visible >= 0)[0]
        selected = valid[visible[valid].argsort(descending=True)[:k]].sort().values
        expected[row, : len(selected)] = selected.int()
    assert torch.equal(actual.cpu(), expected)


def test_row_parallel_qsa_keeps_original_query_order(monkeypatch):
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.amd.ops import qsa, qsa_parallel_index
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 floating index schedule")
    torch.manual_seed(41)
    rows, page, width = 257, 128, 2250
    pages = (width + page - 1) // page
    q = torch.randn((rows, 4, 128), device="cuda", dtype=torch.float16)
    cache = torch.randn((pages, page, 1, 128), device="cuda", dtype=torch.float16)
    table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(2, 1)
    table[1, 1] = -1
    lengths = torch.tensor([9000, 8711], device="cuda", dtype=torch.int32)
    owners = torch.arange(rows, device="cuda", dtype=torch.int32) % 2
    owners[-1] = -1
    positions = 8450 + torch.arange(rows, device="cuda", dtype=torch.int32)
    md = SimpleNamespace(
        block_table=table,
        token_to_req=owners,
        logical_positions=positions,
        seq_lens=lengths,
        max_seq_len=9000,
    )
    scores, visible = qsa.qsa_mqa_paged(
        q,
        cache,
        table,
        owners,
        positions,
        lengths,
        4,
        num_columns=width,
        selection_keys=True,
        visible_only=True,
    )
    part = (rows + 3) // 4
    expected_blocks = torch.full((part * 4, 512), -1, device="cuda", dtype=torch.int32)
    qsa._select_visible_qsa_blocks(scores, visible, expected_blocks[:rows])
    expected = qsa.qsa_select_paged_tokens(
        q, cache, table, owners, positions, lengths, 2048, 4, max_seq_len=9000
    )
    comm = SimpleNamespace(world_size=4, rank_in_group=0, device_group=object())
    monkeypatch.setattr(qsa_parallel_index, "get_tp_group", lambda: comm)

    def gather(joined, local, *, group, async_op):
        assert group is comm.device_group and async_op
        begin = comm.rank_in_group * part
        torch.testing.assert_close(local, expected_blocks[begin : begin + part])
        joined.copy_(expected_blocks)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(qsa_parallel_index.dist, "all_gather_into_tensor", gather)
    for rank in range(4):
        comm.rank_in_group = rank
        output = torch.empty_like(expected)
        result = qsa_parallel_index.select_parallel_qsa(q, cache, md, output)
        assert result.data_ptr() == output.data_ptr()
        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("rows", [8, 63, 65, 128])
def test_mi100_hc_decode_projection(rows):
    from vllm.models.qwen4_exp.amd.ops.hc_decode import hc_decode_projection
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 single-pass projection")
    generator = torch.Generator(device="cuda").manual_seed(338 + rows)
    x = torch.randn(rows, 8192, dtype=torch.float16, device="cuda", generator=generator)
    weight = (
        torch.randn(272, 8192, dtype=torch.float16, device="cuda", generator=generator)
        / 64
    )
    expected = torch.nn.functional.linear(x.float(), weight.float()).half()
    actual = hc_decode_projection(x, weight)
    torch.testing.assert_close(
        actual[:, :256],
        torch.nn.functional.silu(expected[:, :256].float() / 4).half(),
        atol=0.001,
        rtol=0.001,
    )
    torch.testing.assert_close(
        actual[:, 256:260],
        expected[:, 256:260],
        atol=0.001,
        rtol=0.001,
    )


def test_decode_selection_ties_holes_short_rows_and_invalid_owners():
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        _select_visible_qsa_blocks,
        expand_qsa_block_indices_cuda,
    )
    from vllm.models.qwen4_exp.amd.ops.qsa_decode import select_decode_tokens
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 verification selector")
    device = "cuda"
    columns = torch.arange(12288, dtype=torch.int64, device=device)[None, :]
    rows = torch.arange(8, dtype=torch.int64, device=device)[:, None]
    visible = torch.tensor(
        [0, 2, 32, 509, 512, 513, 4100, 9500], dtype=torch.int32, device=device
    )
    # Repeated scores force the logical-index tie breaker at the selection cutoff.
    scores = (((17 * columns + rows) % 13) << 32) | (0x7FFFFFFF - columns)
    scores.masked_fill_(
        (columns >= visible[:, None]) | ((columns + rows) % 17 == 0), -1
    )
    positions = 4 * visible + torch.tensor(
        [-1, 0, 1, 2, -1, 0, 1, 2], device=device, dtype=torch.int32
    )
    owners = torch.arange(-1, 7, device=device, dtype=torch.int32)
    lengths = positions[1:] + 1
    blocks = torch.empty((8, 512), device=device, dtype=torch.int32)
    _select_visible_qsa_blocks(scores, visible, blocks)
    reference = expand_qsa_block_indices_cuda(
        blocks, positions, lengths, owners, 4, 2048
    )
    storage = torch.full((8, 2059), -42, dtype=torch.int32, device=device)
    result = storage[:, 4:-4]
    select_decode_tokens(scores, visible, positions, lengths, owners, result)
    assert torch.equal(result, reference)
    assert torch.all(storage[:, :4] == -42) and torch.all(storage[:, -4:] == -42)
