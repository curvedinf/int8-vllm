# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``fractional_q4``: Meta's packed INT4 format for Muse Glimmer 1.5 30B INT4
and its DFlash-2 assistant.

The reference functions are ports of Meta's eager implementation and are
checked against the published formulas. The packed layers are checked against
those functions: operands bit for bit, GEMM outputs within summation order.
"""

import pytest
import torch

from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4W4A8Config,
)
from vllm.model_executor.layers.quantization.fractional_q4 import methods as M
from vllm.model_executor.layers.quantization.fractional_q4 import reference as ref


def _bf16(value: float) -> float:
    return torch.tensor(value, dtype=torch.float32).bfloat16().float().item()


# ---------------------------------------------------------------------------
# Reference arithmetic
# ---------------------------------------------------------------------------


def test_unpack_uint4_low_nibble_is_even_column():
    codes = torch.tensor([[0x21, 0x43, 0x65, 0x87]], dtype=torch.uint8)
    # Byte 0x21: low nibble 1 is column 0, high nibble 2 is column 1.
    assert ref.unpack_uint4(codes).tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]


def test_dequant_rows_is_the_checkpoint_formula():
    torch.manual_seed(0)
    n, k, group = 8, 1024, 256
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(n, k // group) * 0.01).half()
    offset = (torch.rand(n, k // group) * 16 - 8).half()
    # packed_quant_config.json: ((q.float().view(N, K // 256, 256) +
    # weight_offset.float()[..., None]) * weight_scale.float()[..., None]
    # ).view(N, K).to(torch.bfloat16)
    q = (
        torch.stack([(codes & 0x0F).long(), (codes >> 4).long()], dim=-1)
        .reshape(n, k)
        .float()
    )
    expected = (
        (
            (q.view(n, k // group, group) + offset.float()[..., None])
            * scale.float()[..., None]
        )
        .view(n, k)
        .to(torch.bfloat16)
    )
    out = ref.dequant_rows(codes, scale, offset)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


def test_dequant_rows_hand_values():
    # q = 3, offset = -7.5, scale = 0.25 -> (3 - 7.5) * 0.25 = -1.125 exactly.
    codes = torch.tensor([[0x00] * 2 + [0x03] + [0x00] * 125], dtype=torch.uint8)
    scale = torch.tensor([[0.25]], dtype=torch.float16)
    offset = torch.tensor([[-7.5]], dtype=torch.float16)
    row = ref.dequant_rows(codes, scale, offset)[0]
    # Column 4 is the low nibble of byte 2.
    assert row[4].float().item() == -1.125
    assert row[0].float().item() == -1.875  # (0 - 7.5) * 0.25
    # A fractional offset is not rounded to an integer code.
    offset = torch.tensor([[-7.4296875]], dtype=torch.float16)
    row = ref.dequant_rows(codes, scale, offset)[0]
    assert row[4].float().item() == _bf16((3.0 - 7.4296875) * 0.25)


def test_dequant_affine_rows_is_multiply_then_add():
    torch.manual_seed(1)
    n, k, group = 4, 256, 32
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(n, k // group) * 0.01).half()
    minimum = (torch.rand(n, k // group) * 0.02 - 0.01).half()
    q = (
        torch.stack([(codes & 0x0F).long(), (codes >> 4).long()], dim=-1)
        .reshape(n, k)
        .float()
    )
    expected = (
        (q.view(n, -1, group) * scale.float()[..., None] + minimum.float()[..., None])
        .view(n, k)
        .to(torch.bfloat16)
    )
    out = ref.dequant_affine_rows(codes, scale, minimum)
    assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


def test_dequant_sym_rows():
    torch.manual_seed(2)
    n, k, group = 4, 256, 32
    codes = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scale = (torch.rand(n, k // group) * 0.01).half()
    expected = (
        (codes.float().view(n, -1, group) * scale.float()[..., None])
        .view(n, k)
        .to(torch.bfloat16)
    )
    out = ref.dequant_sym_rows(codes, scale)
    assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


def test_quantize_per_token_int8_formula():
    x = torch.tensor([[0.5, -0.25, 0.125, 0.0]])
    amax = x.abs().amax(-1, keepdim=True)
    scale = (amax * (1 / 127)).clamp_min(2**-24).half().float()
    codes, out_scale = ref.quantize_per_token_int8(x)
    assert torch.equal(out_scale, scale)
    assert codes.dtype == torch.float32 and out_scale.dtype == torch.float32
    expected = (x.float() / scale).round().clamp(-127, 127)
    assert torch.equal(codes, expected)
    assert codes[0, :3].tolist() == [127.0, -64.0, 32.0]


def test_quantize_per_token_int8_scale_is_fp16_and_rounds_half_to_even():
    # amax chosen so amax * (1/127) is not exactly representable in fp16.
    x = torch.full((1, 512), 0.1234567, dtype=torch.bfloat16)
    _, scale = ref.quantize_per_token_int8(x)
    raw = x.float().abs().amax(-1, keepdim=True) * (1 / 127)
    assert scale.item() == raw.half().float().item()
    assert scale.item() != raw.item()
    # 0.5 rounds to 0 and 1.5 rounds to 2 (half to even).
    half = torch.tensor([[0.5, 1.5, 2.5, -0.5]])
    scale = torch.tensor([[1.0]])
    codes = (half / scale).round().clamp(-127, 127)
    assert codes.tolist() == [[0.0, 2.0, 2.0, -0.0]]


def test_quantize_per_token_int8_shard_uses_the_full_row_amax():
    torch.manual_seed(3)
    x = torch.randn(9, 512).bfloat16()
    full_codes, full_scale = ref.quantize_per_token_int8(x)
    full_amax = x.float().abs().amax(-1, keepdim=True)
    left = x[:, :192]
    left_codes, left_scale = ref.quantize_per_token_int8(left, full_amax)
    assert torch.equal(left_scale, full_scale)
    assert torch.equal(left_codes, full_codes[:, :192])


def test_quantize_per_token_int8_clamps_and_floors_scale():
    x = torch.tensor([[1e-6, -1e-6, 3e-7]])
    codes, scale = ref.quantize_per_token_int8(x)
    assert scale.item() == 2**-24  # clamp_min(2**-24), exact in fp16
    assert codes.abs().max().item() <= 127
    x = torch.zeros(1, 8)
    codes, scale = ref.quantize_per_token_int8(x)
    assert scale.item() == 2**-24 and codes.abs().max().item() == 0.0


def test_fake_quant_per_token_int8_returns_bf16_codes_times_scale():
    torch.manual_seed(4)
    x = torch.randn(5, 640).bfloat16()
    out = ref.fake_quant_per_token_int8(x)
    codes, scale = ref.quantize_per_token_int8(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(
        out.view(torch.uint16), (codes * scale).bfloat16().view(torch.uint16)
    )


def test_fractional_q4_qdq_is_the_reference_formula():
    torch.manual_seed(5)
    x = torch.randn(3, 4, 128).bfloat16()
    out = ref.fractional_q4_qdq(x, 32)
    rows = x.float().unflatten(-1, (4, 32))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2**-24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0, 15)
    expected = ((codes + offset) * scale).flatten(-2).to(x.dtype)
    assert out.dtype == x.dtype
    assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


def test_fractional_q4_qdq_bounds_and_constant_group():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0] * 8])
    out = ref.fractional_q4_qdq(x, 32)
    # Span 3 -> scale fp16(0.2); every value is code + offset.
    assert out.min().item() >= 1.0 - 0.2 and out.max().item() <= 4.0 + 0.2
    const = torch.full((1, 1, 64), 2.5)
    out = ref.fractional_q4_qdq(const, 32)
    # A constant group has span |high| = 2.5 -> scale fp16(1/6); 2.5 is code 15
    # at offset 0 only approximately, so the round trip must stay finite and
    # inside the grid's reach.
    assert torch.isfinite(out).all()
    assert out.abs().max().item() <= 15 * (2.5 / 15.0) + 1e-3


def test_fractional_q4_qdq_groups_are_independent():
    torch.manual_seed(6)
    x = torch.randn(2, 128).bfloat16()
    whole = ref.fractional_q4_qdq(x, 32)
    halves = torch.cat(
        [ref.fractional_q4_qdq(x[:, :64], 32), ref.fractional_q4_qdq(x[:, 64:], 32)],
        dim=-1,
    )
    assert torch.equal(whole, halves)


def test_packed_linear_matches_single_gemm_within_summation_order():
    torch.manual_seed(7)
    n, k = 300, 512
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(n, k // 256) * 0.02).half()
    offset = (torch.rand(n, k // 256) * 16 - 8).half()
    x = torch.randn(17, k).bfloat16()
    out = ref.packed_linear(x, codes, scale, offset)
    single = torch.nn.functional.linear(
        ref.fake_quant_per_token_int8(x), ref.dequant_rows(codes, scale, offset)
    )
    assert out.shape == (17, n) and out.dtype == torch.bfloat16
    assert _bf16_ulp_rel(out, single) <= 2**-7


def test_packed_embedding_gathers_dequantized_rows():
    torch.manual_seed(8)
    codes = torch.randint(0, 256, (10, 128), dtype=torch.uint8)
    scale = torch.rand(10, 1).half()
    offset = (torch.rand(10, 1) * 8 - 4).half()
    ids = torch.tensor([[3, 0], [9, 9]])
    out = ref.packed_embedding(ids, codes, scale, offset)
    rows = ref.dequant_rows(codes, scale, offset)
    assert out.shape == (2, 2, 256) and out.dtype == torch.bfloat16
    assert torch.equal(
        out.view(torch.uint16),
        rows[ids.reshape(-1)].view(torch.uint16).reshape(2, 2, 256),
    )


# ---------------------------------------------------------------------------
# Config and method routing
# ---------------------------------------------------------------------------


def test_config_from_config_validates_the_checkpoint_fields():
    good = {
        "quant_method": "fractional_q4",
        "bits": 4,
        "group_size": 256,
        "format": "packed",
    }
    assert FractionalQ4Config.from_config(good).get_name() == "fractional_q4"
    assert FractionalQ4W4A8Config.from_config(good).get_name() == "fractional_q4_w4a8"
    for bad in (
        {"quant_method": "gptq"},
        {"quant_method": "fractional_q4", "bits": 8},
        {"quant_method": "fractional_q4", "bits": 4, "group_size": 128},
    ):
        with pytest.raises(ValueError):
            FractionalQ4Config.from_config(bad)
    assert FractionalQ4Config.get_supported_act_dtypes() == [torch.bfloat16]
    assert FractionalQ4Config.get_config_filenames() == []


def test_override_routes_the_target_to_w4a8():
    quant_cfg = {"quant_method": "fractional_q4"}

    class Cfg:
        model_type = "muse_glimmer"

    assert (
        FractionalQ4Config.override_quantization_method(quant_cfg, None, Cfg())
        == "fractional_q4_w4a8"
    )
    Cfg.model_type = "qwen3"
    assert (
        FractionalQ4Config.override_quantization_method(quant_cfg, None, Cfg()) is None
    )
    assert (
        FractionalQ4Config.override_quantization_method(
            {"quant_method": "gptq"}, None, Cfg()
        )
        is None
    )


def test_quant_method_routing_by_name():
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        ReplicatedLinear,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    def _bare(cls):
        # isinstance() only: no layer construction is needed to route a name.
        return cls.__new__(cls)

    def route(config, layer_cls, prefix):
        method = config.get_quant_method(_bare(layer_cls), prefix)
        return None if method is None else type(method).__name__

    draft = FractionalQ4Config()
    assert (
        route(draft, ColumnParallelLinear, "model.layers.60.self_attn.qkv_proj")
        == "FractionalQ4LinearMethod"
    )
    assert route(draft, ReplicatedLinear, "model.fc") == "FractionalQ4LinearMethod"
    # The drafter's conv projections and selector stay unquantized.
    assert (
        route(
            draft, ReplicatedLinear, "model.layers.60.attention_conv.kernel_projection"
        )
        is None
    )
    assert (
        route(draft, ReplicatedLinear, "model.candidate_selector.hidden_projection")
        is None
    )
    assert route(draft, ParallelLMHead, "lm_head") is None

    target = FractionalQ4W4A8Config()
    assert route(target, ParallelLMHead, "lm_head") == "FractionalQ4LinearMethod"
    assert (
        route(target, VocabParallelEmbedding, "model.embed_tokens")
        == "FractionalQ4EmbeddingMethod"
    )
    assert (
        route(target, ColumnParallelLinear, "model.layers.3.self_attn.output_gate_proj")
        == "FractionalQ4LinearMethod"
    )
    assert (
        route(
            target, ColumnParallelLinear, "vision_encoder.transformer.7.attn.qkv_proj"
        )
        == "FractionalQ4VisionQKVMethod"
    )
    assert (
        route(target, ColumnParallelLinear, "vision_encoder.transformer.7.mlp.c_fc")
        == "FractionalQ4LinearMethod"
    )
    assert (
        route(target, ColumnParallelLinear, "vision_encoder.transformer.7.mlp.c_proj")
        == "FractionalQ4LinearMethod"
    )

    for prefix, name in (
        ("vision_encoder.transformer.7.attn.o_proj", "affine"),
        ("vision_encoder.transformer.7.mlp.c_fc", "affine"),
        ("vision_encoder.transformer.7.mlp.c_proj", "int8"),
    ):
        method = target.get_quant_method(_bare(ColumnParallelLinear), prefix)
        assert method.fmt == name and not method.quantized_act
    # Norms and anything that is not a packed layer stay unquantized.
    assert target.get_quant_method(torch.nn.RMSNorm(8), "model.norm") is None
    assert draft.get_quant_method(torch.nn.RMSNorm(8), "model.hidden_norm") is None


def _bare(cls):
    return cls.__new__(cls)


def test_activation_quantization_flags():
    target = FractionalQ4W4A8Config()
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    lm = target.get_quant_method(_bare(ParallelLMHead), "lm_head")
    assert lm.quantized_act and lm.fmt == "fractional"
    draft = FractionalQ4Config.get_quant_method(
        FractionalQ4Config(), _bare(ColumnParallelLinear), "model.fc"
    )
    assert not draft.quantized_act


def test_row_shard_groups():
    # TP4 down_proj: each rank holds 4992 columns of 19968 (78 groups of 256).
    assert [M._shard_groups(r * 4992, 4992, 256) for r in range(4)] == [
        (0, 20),
        (19, 39),
        (39, 59),
        (58, 78),
    ]
    # TP2 is aligned: 9984 columns = 39 whole groups.
    assert [M._shard_groups(r * 9984, 9984, 256) for r in range(2)] == [
        (0, 39),
        (39, 78),
    ]


# ---------------------------------------------------------------------------
# Packed layers on one ROCm GPU
# ---------------------------------------------------------------------------


def _gpu_env():
    """One ROCm GPU with a single-process tensor-parallel group.

    The conftest cleanup fixture destroys the group after every test, so each
    test initializes it again.
    """
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("needs one ROCm GPU")
    pytest.importorskip("aiter.ops.triton.gemm.basic.gemm_w4_zpf16")
    from vllm.distributed import ensure_model_parallel_initialized
    from vllm.utils.network_utils import get_open_port

    from ..utils import init_test_distributed_environment

    init_test_distributed_environment(1, 1, 0, str(get_open_port()))
    ensure_model_parallel_initialized(1, 1)


def _rand_pack(n, k, group, dev, fmt):
    g = torch.Generator(device="cpu").manual_seed(n * 7919 + k)
    if fmt == "int8":
        codes = torch.randint(-127, 128, (n, k), generator=g).to(torch.int8).to(dev)
        scale = (torch.rand(n, k // group, generator=g) * 0.01 + 1e-4).half().to(dev)
        return {"weight_packed": codes, "weight_scale": scale}
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g).to(dev)
    scale = (torch.rand(n, k // group, generator=g) * 0.01 + 1e-4).half().to(dev)
    zero = (torch.rand(n, k // group, generator=g) * 16 - 8).half().to(dev)
    if fmt == "affine":
        return {"weight_packed": codes, "weight_scale": scale, "weight_min": zero}
    return {"weight_packed": codes, "weight_scale": scale, "weight_offset": zero}


def _dense(tensors, fmt):
    if fmt == "int8":
        return ref.dequant_sym_rows(tensors["weight_packed"], tensors["weight_scale"])
    if fmt == "affine":
        return ref.dequant_affine_rows(
            tensors["weight_packed"], tensors["weight_scale"], tensors["weight_min"]
        )
    return ref.dequant_rows(
        tensors["weight_packed"], tensors["weight_scale"], tensors["weight_offset"]
    )


def _load(layer, tensors, shard_id=None):
    """Load checkpoint tensors the way the model loader does: into the
    layer's (CPU) parameters, then move the layer to the GPU. A whole-tensor
    load is checked byte for byte; a shard lands in one slice of a fused
    parameter and is checked by the caller."""
    for name, tensor in tensors.items():
        param = getattr(layer, name)
        loaded = tensor.to(param.device)
        if shard_id is None:
            layer.weight_loader(param, loaded)
            assert torch.equal(
                param.data.to(torch.int16).cpu(), loaded.to(torch.int16).cpu()
            ), name
        else:
            layer.weight_loader(param, loaded, shard_id)
    layer.cuda()


def _bf16_ulp_rel(got: torch.Tensor, want: torch.Tensor) -> float:
    """Largest difference relative to the largest magnitude: one BF16 ulp is
    2^-8 of a value's magnitude, so a last-bit difference shows as <= 2^-7
    of the maximum."""
    return ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()


def test_full_row_amax_exchange_matches_the_gathered_maximum(monkeypatch):
    """The row-amax exchange of a row shard: four ranks through the real
    function with the collectives replaced by what they compute. Every rank
    must end with the maximum over the whole row, bit for bit, exactly what an
    all-gather of the pieces gives. (The same check on a real four-GPU custom
    all-reduce is ``agents/tmp/glimmer15/amax_tp4_check.py``.)"""
    from types import SimpleNamespace

    rows, width, world = 37, 1252, 4
    torch.manual_seed(5)
    shards = [(torch.randn(rows, width) * 10 ** (r - 1.5)).abs() for r in range(world)]
    shards[2][3] = 0.0  # a zero row on one rank: amax 0 there
    pieces = [s.amax(-1) for s in shards]
    want = torch.stack(pieces, -1).amax(-1)
    group = SimpleNamespace(world_size=world, rank=0)
    monkeypatch.setattr(M, "get_tp_group", lambda: group)
    buffers, views = {}, {}

    def as_rank(r):
        # each rank has its own exchange buffer, as in its own process
        group.rank = r
        buffers.setdefault(r, {})
        monkeypatch.setattr(M, "_AMAX_EXCHANGE", buffers[r])

    def sum_of_views(view):
        views[group.rank] = view.clone()
        return sum(views[r] for r in sorted(views))

    monkeypatch.setattr(M, "tensor_model_parallel_all_reduce", sum_of_views)
    for r in range(world):  # first round: every rank publishes its column
        as_rank(r)
        M._full_row_amax(pieces[r])
    for r in range(world):
        as_rank(r)
        assert torch.equal(M._full_row_amax(pieces[r]), want)
    # only this rank's column is ever written; the rest of its buffer stays 0
    for r in range(world):
        assert views[r][:, r].equal(pieces[r])
        assert views[r][:, [c for c in range(world) if c != r]].eq(0).all()

    # The switch that keeps the earlier all-gather exchange gives the same.
    monkeypatch.setattr(M, "_AMAX_ALL_GATHER", True)
    monkeypatch.setattr(
        M, "tensor_model_parallel_all_gather", lambda col: torch.stack(pieces, -1)
    )
    for r in range(world):
        as_rank(r)
        assert torch.equal(M._full_row_amax(pieces[r]), want)

    # one rank: nothing to exchange
    group.world_size = 1
    assert M._full_row_amax(pieces[0]) is pieces[0]


def test_shard_quantize_through_the_exchange_is_the_full_row_amax(monkeypatch):
    """``_shard_quantize`` on a tensor-parallel row shard: four ranks through
    the real function, the collectives replaced by what they compute. With one
    wavefront a row (M >= 64) the exchange is pass 1's column of the buffer and
    one all-reduce; the result is the slice quantized with its row's amax, bit
    for bit, on that path and on the small-batch one. A first round publishes
    every rank's column; the all-reduce of the views is checked from the
    second round on, when they all exist."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

    assert w4a8.available(), str(w4a8.last_error())[-400:]
    world = 4
    torch.manual_seed(23)
    for m, length in ((128, 1024), (64, 4992), (32, 4992), (4, 1024)):
        full = (
            (torch.randn(m, world * length) * 10 ** torch.empty(m, 1).uniform_(-2, 2))
            .to(torch.bfloat16)
            .cuda()
        )
        pieces = [
            full[:, r * length : (r + 1) * length].float().abs().amax(-1)
            for r in range(world)
        ]
        row_amax = torch.stack(pieces, -1).amax(-1)
        state = {
            "group": SimpleNamespace(world_size=world, rank=0),
            "buffers": {},
            "views": {},
        }

        def as_rank(r, state=state, monkeypatch=monkeypatch):
            state["group"].rank = r
            state["buffers"].setdefault(r, {})
            monkeypatch.setattr(M, "_AMAX_EXCHANGE", state["buffers"][r])

        def sum_of_views(view, state=state):
            state["views"][state["group"].rank] = view.clone()
            return sum(state["views"][r] for r in sorted(state["views"]))

        monkeypatch.setattr(M, "get_tp_group", lambda state=state: state["group"])
        monkeypatch.setattr(M, "tensor_model_parallel_all_reduce", sum_of_views)
        mt = (
            max(1, (m + 15) // 16)
            if m > 64
            else (1 if m <= 16 else 2 if m <= 32 else 4)
        )

        def run_round(check, length=length, full=full, mt=mt, row_amax=row_amax, m=m):
            for r in range(world):
                as_rank(r)
                k0 = r * length
                xs = full[:, k0 : k0 + length].contiguous()
                codes, codes_t, scale, gsum = M._shard_quantize(
                    xs, k0, length, mt, None
                )
                if check:
                    gsum_ref = torch.zeros_like(gsum)
                    ref = w4a8.quantize_with(xs, k0, length, mt, row_amax, gsum_ref)
                    for got, want in zip((codes, codes_t, scale, gsum), ref):
                        a = (
                            got.view(torch.int16)
                            if got.dtype == torch.float16
                            else got.view(torch.uint8)
                        )
                        b = (
                            want.view(torch.int16)
                            if want.dtype == torch.float16
                            else want.view(torch.uint8)
                        )
                        assert torch.equal(a, b), (m, length, r)

        run_round(check=False)  # every rank publishes its column
        run_round(check=True)
        # each rank's buffer: its own column published, the others never written
        for r in range(world):
            assert state["views"][r][:, r].equal(pieces[r])
            others = [c for c in range(world) if c != r]
            assert state["views"][r][:, others].eq(0).all()


@pytest.mark.parametrize(
    "shape",
    [
        (1, 128),
        (7, 128),
        (33, 6656),
        (128, 6656),
        (2048, 6656),
        (5, 1023),
        (2, 16, 6656),
    ],
)
@pytest.mark.parametrize("with_scale", [False, True])
def test_muse_glimmer_rms_norm_is_the_eager_chain_bit_for_bit(shape, with_scale):
    """``MuseGlimmerRMSNorm`` keeps torch's per-row reduction and ``rsqrt``
    and does the five elementwise ops in one kernel; the result is the eager
    ``(x.float() * rsqrt(mean(x.float()^2) + eps)) * (w.float() + 1)`` cast
    to BF16, value for value."""
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerRMSNorm

    if not torch.cuda.is_available():
        pytest.skip("needs one GPU")
    torch.manual_seed(3)
    norm = MuseGlimmerRMSNorm(shape[-1], eps=1e-6, weight_offset=1).cuda()
    if with_scale:
        norm.weight.data.copy_(torch.randn(shape[-1], device="cuda").to(torch.bfloat16))
    x = (
        torch.randn(*shape, device="cuda") * 10 ** torch.randint(-3, 4, (1,)).item()
    ).to(torch.bfloat16)
    if len(shape) == 2:
        x[0] = 0.0  # a zero row: rsqrt(eps)
        x[-1, -1] = 3.0e38
    out = norm(x)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + norm.eps)
    if with_scale:
        ref = ref * (norm.weight.float() + 1)
    ref = ref.type_as(x)
    assert out.shape == x.shape
    assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.parametrize(
    ("n", "rows", "lanes"),
    [
        (128, 1, 32),  # the QK-norm's row: 32 float4s, one a thread
        (128, 65536, 32),
        (256, 7, 64),
        (512, 64, 64),  # two float4s a thread
        (6656, 8, 64),  # the hidden norm: 1664 float4s, 26 a thread
        (6656, 128, 64),
        (6656, 4096, 64),
        (6656, 7, None),  # fewer than 8 rows: ATen widens the block past one warp
        (6656, 1, None),
        (512, 5, None),
        (1023, 4, None),  # not a whole number of float4s
        (8192, 8, None),  # 128 values a thread: ATen splits the row across warps
        (64, 128, None),  # not vectorized
    ],
)
def test_row_lanes_is_atens_row_layout(n, rows, lanes):
    """``row_lanes`` names the thread count of ATen's reduction where that keeps
    a row in one warp (the layout the kernel reproduces) and nothing where it
    does not."""
    from vllm.model_executor.layers.rmsnorm_apply import row_lanes

    assert row_lanes(n, rows) == lanes


@pytest.mark.parametrize(
    ("n", "rows"),
    [
        (128, 1),
        (128, 1024),
        (128, 65536),
        (256, 128),
        (320, 9),  # not a whole number of float4s a thread: the general path
        (512, 64),
        (1664, 33),  # the general path
        (4096, 64),  # 16 a thread
        (6656, 8),
        (6656, 48),
        (6656, 128),
    ],
)
@pytest.mark.parametrize("with_weight", [False, True])
@pytest.mark.parametrize("scale", [None, 0.08838834764831845])
def test_fused_rms_norm_is_the_eager_chain_scales_included(n, rows, with_weight, scale):
    """The one-kernel RMSNorm (kernels/rms_norm.hip) is the eager chain bit for
    bit: every output, and every row's scale in its FP32 bits, which is where
    a different summation order or a differently rounded ``rsqrt`` would show
    (a scale one unit off almost never moves a BF16 output)."""
    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8
    from vllm.model_executor.layers.rmsnorm_apply import row_lanes

    if not torch.cuda.is_available():
        pytest.skip("needs one GPU")
    assert w4a8.available(), str(w4a8.last_error())[-400:]
    lanes = row_lanes(n, rows)
    assert lanes is not None, "this shape takes the kernel"
    torch.manual_seed(11)
    g = torch.Generator().manual_seed(11)
    weight = (
        (torch.randn(n, generator=g) * 0.2 + 1).to(torch.bfloat16).cuda()
        if with_weight
        else None
    )
    offset = 1 if with_weight else 0
    for magnitude in (1e-6, 1.0, 1e4):
        x = (torch.randn(rows, n, generator=g) * magnitude).to(torch.bfloat16).cuda()
        x[0] = 0.0  # a zero row: rsqrt(eps)
        x[-1, -1] = 3.0e38  # one value far above the rest of its row
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        expected = xf * rstd
        if with_weight:
            expected = expected * (weight.float() + offset)
        expected = expected.to(torch.bfloat16)
        if scale is not None:
            expected = expected * scale
        rstd_out = torch.empty(rows, dtype=torch.float32, device="cuda")
        out = w4a8._ext().rms_norm(
            x,
            weight if weight is not None else torch.Tensor(),
            offset,
            1e-6,
            lanes,
            0.0 if scale is None else scale,
            rstd_out,
        )
        assert out.dtype == torch.bfloat16 and out.shape == x.shape
        assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))
        assert torch.equal(
            rstd_out.view(torch.int32), rstd.reshape(-1).view(torch.int32)
        )


@pytest.mark.parametrize(
    ("n", "rows"),
    [(128, 8), (256, 33), (512, 64), (4096, 128), (6656, 8), (6656, 48), (6656, 2048)],
)
@pytest.mark.parametrize(
    ("with_w1", "with_w2"), [(True, True), (False, True), (False, False)]
)
def test_fused_rms_norm_add_norm_is_the_eager_chain(n, rows, with_w1, with_w2):
    """A decoder layer's boundary in one kernel (kernels/rms_norm.hip,
    ``rms_norm_add_norm``): ``y = norm_a(h)``, ``s = r + y``, ``z = norm_b(s)``
    is the eager chain bit for bit, in s and in z."""
    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8
    from vllm.model_executor.layers.rmsnorm_apply import rms_norm_add_norm, row_lanes
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerRMSNorm

    if not torch.cuda.is_available():
        pytest.skip("needs one GPU")
    assert w4a8.available(), str(w4a8.last_error())[-400:]
    assert row_lanes(n, rows) is not None, "this shape takes the kernel"
    g = torch.Generator().manual_seed(23)
    norm_a = MuseGlimmerRMSNorm(n, eps=1e-6, with_scale=with_w1, weight_offset=1).cuda()
    norm_b = MuseGlimmerRMSNorm(n, eps=1e-5, with_scale=with_w2, weight_offset=1).cuda()
    if with_w1:  # the model's weights are BF16 (a fresh parameter is FP32)
        norm_a.weight.data = ((torch.randn(n, generator=g) * 0.2 + 1).bfloat16()).cuda()
    if with_w2:
        norm_b.weight.data = (
            (torch.randn(n, generator=g) * 0.3 + 0.9).bfloat16()
        ).cuda()

    def eager_norm(x, norm):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps)
        if norm.with_scale:
            out = out * (norm.weight.float() + norm.weight_offset)
        return out.type_as(x)

    for magnitude in (1e-6, 1.0, 1e3):
        h = ((torch.randn(rows, n, generator=g) * magnitude).bfloat16()).cuda()
        r = ((torch.randn(rows, n, generator=g) * 3).bfloat16()).cuda()
        h[0] = 0.0  # a zero row through the first norm
        h[-1, -1] = 3.0e38
        s_ref = r + eager_norm(h, norm_a)
        z_ref = eager_norm(s_ref, norm_b)
        out = rms_norm_add_norm(h, r, norm_a, norm_b)
        assert out is not None
        z, s = out
        assert torch.equal(s.view(torch.uint16), s_ref.view(torch.uint16)), "s"
        assert torch.equal(z.view(torch.uint16), z_ref.view(torch.uint16)), "z"
    # the fallbacks: a non-contiguous r, an FP32 h, a weight of another dtype
    h = torch.randn(rows, n, generator=g).bfloat16().cuda()
    r = torch.randn(rows, 2 * n, generator=g).bfloat16().cuda()
    assert rms_norm_add_norm(h, r[:, :n], norm_a, norm_b) is None
    assert rms_norm_add_norm(h.float(), h.clone(), norm_a, norm_b) is None
    if with_w1:
        norm_a.weight.data = norm_a.weight.data.float()
        assert rms_norm_add_norm(h, h.clone(), norm_a, norm_b) is None
    assert rms_norm_add_norm(h, h.clone(), norm_b, norm_b) is not None


def test_rms_norm_reads_head_views_and_falls_back_to_the_eager_chain(monkeypatch):
    """``rms_norm``: the attention's q and k are [tokens, heads, 128] views of
    the qkv output, normed without a copy; a shape ATen gives more than one
    warp is the eager chain; and the kernel is what runs where it applies."""
    from vllm.model_executor.layers import rmsnorm_apply as R
    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

    if not torch.cuda.is_available():
        pytest.skip("needs one GPU")
    assert w4a8.available(), str(w4a8.last_error())[-400:]
    calls = []
    real = w4a8._ext().rms_norm

    def counted(*args):
        calls.append(tuple(args[0].shape))
        return real(*args)

    monkeypatch.setattr(w4a8._ext(), "rms_norm", counted)
    eps = 1e-6
    scale = 0.08838834764831845
    for tokens in (4, 48, 128, 2048):
        g = torch.Generator().manual_seed(5)
        qkv = (torch.randn(tokens, 2304, generator=g) * 3).to(torch.bfloat16).cuda()
        q = qkv[:, :1024].view(tokens, 8, 128)
        k = qkv[:, 1024:1280].view(tokens, 2, 128)
        calls.clear()
        qn = R.rms_norm(q, None, 0, eps, scale)
        kn = R.rms_norm(k, None, 0, eps)
        assert calls == [(tokens, 8, 128), (tokens, 2, 128)], (
            "two kernel calls, on the views"
        )
        for view, got, sc in ((q, qn, scale), (k, kn, None)):
            flat = view.reshape(-1, 128)  # the eager chain's copy
            ref = flat.float() * torch.rsqrt(
                flat.float().pow(2).mean(-1, keepdim=True) + eps
            )
            ref = ref.to(torch.bfloat16)
            if sc is not None:
                ref = ref * sc
            assert got.is_contiguous() and got.shape == view.shape
            assert torch.equal(
                got.reshape(-1).view(torch.uint16), ref.reshape(-1).view(torch.uint16)
            )

    # the hidden norm with a BF16 weight at 128 rows: the kernel, one call
    x = (torch.randn(128, 6656, generator=g) * 2).to(torch.bfloat16).cuda()
    w = (torch.randn(6656, generator=g) * 0.1 + 1).to(torch.bfloat16).cuda()
    calls.clear()
    out = R.rms_norm(x, w, 1, eps)
    assert calls == [(128, 6656)]
    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    ref = (ref * (w.float() + 1)).to(torch.bfloat16)
    assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16))

    # the same norm with fewer than 8 rows: ATen widens the block, so the eager chain
    x = (torch.randn(4, 6656, generator=g) * 2).to(torch.bfloat16).cuda()
    calls.clear()
    out = R.rms_norm(x, w, 1, eps)
    assert calls == []
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    assert torch.equal(
        out.view(torch.uint16),
        (ref * (w.float() + 1)).to(torch.bfloat16).view(torch.uint16),
    )


def test_muse_glimmer_rms_norm_scale_is_the_eager_multiply():
    """``MuseGlimmerRMSNorm(x, scale)`` is the norm followed by the eager scalar
    multiply: rounded to BF16 first, scaled in FP32, rounded again."""
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerRMSNorm

    if not torch.cuda.is_available():
        pytest.skip("needs one GPU")
    torch.manual_seed(19)
    norm = MuseGlimmerRMSNorm(eps=1e-6, with_scale=False).cuda()
    x = (
        (torch.randn(1024, 128) * 10 ** torch.randint(-3, 4, (1,)).item())
        .to(torch.bfloat16)
        .cuda()
    )
    scale = 0.08838834764831845
    out = norm(x, scale=scale)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + norm.eps)
    ref = (ref.to(torch.bfloat16) * scale).view(torch.uint16)
    assert torch.equal(out.view(torch.uint16), ref)


def test_drafter_conv_projection_takes_no_quant_method():
    """The assistant stores ``attention_conv.kernel_projection`` and
    ``mlp_conv.kernel_projection`` as plain BF16 weights. The config routes no
    method to them, and the conv block builds them unquantized; with the config
    passed through, ``LinearBase.__init__`` raises ("All linear layers should
    support quant method") and the TP4 boot with the drafter dies."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv

    config = FractionalQ4Config()
    for prefix in ("layers.0.attention_conv", "layers.3.mlp_conv"):
        assert config.get_quant_method(None, prefix + ".kernel_projection") is None
    _gpu_env()
    conv = DFlashGroupedConv(
        hidden_size=128,
        taps=2,
        group_size=16,
        block_size=16,
        params_dtype=torch.bfloat16,
        prefix="layers.0.attention_conv",
        quant_config=config,
    )
    assert conv.exact_bf16
    assert isinstance(conv.kernel_projection.quant_method, UnquantizedLinearMethod)
    assert conv.kernel_projection.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("fmt", ["fractional", "affine", "int8"])
@pytest.mark.parametrize("quantized_act", [False, True])
def test_packed_linear_matches_reference(fmt, quantized_act):
    _gpu_env()
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    dev = "cuda"
    k, n = 1024, 320
    method = M.FractionalQ4LinearMethod(quantized_act=quantized_act, fmt=fmt)
    layer = ColumnParallelLinear(k, n, bias=False, quant_config=None, prefix="t.proj")
    layer.quant_method = method
    method.create_weights(
        layer, k, [n], k, n, torch.bfloat16, weight_loader=layer.weight_loader
    )
    tensors = _rand_pack(n, k, M.GROUP_SIZES[fmt], dev, fmt)
    _load(layer, tensors)
    method.process_weights_after_loading(layer)
    assert layer.fq4_k == k and layer.fq4_k_offset == 0

    x = torch.randn(37, k, device=dev).bfloat16()
    y = method.apply(layer, x)
    assert y.shape == (37, n) and y.dtype == torch.bfloat16

    # The reference chain on the same operands.
    x_ref = ref.fake_quant_per_token_int8(x) if quantized_act else x
    want = torch.nn.functional.linear(x_ref, _dense(tensors, fmt))
    assert _bf16_ulp_rel(y, want) <= 2**-7

    if not quantized_act:
        # One-hot probes read the in-kernel weight rows: bit for bit.
        probe = torch.eye(k, device=dev).bfloat16()
        rows = method.apply(layer, probe)
        dense = _dense(tensors, fmt).t().contiguous()
        assert torch.equal(rows.view(torch.uint16), dense.view(torch.uint16))
    elif fmt == "fractional" and M.w4a8.available():
        # Meta's inference kernels (gfx908) replaced the layer's weights with
        # their kernel layout; the exact result and Meta's bound are checked in
        # tests/quantization/test_fractional_q4_w4a8.py.
        pass
    else:
        # The activation quantization is the only difference from W4A16.
        plain = M.FractionalQ4LinearMethod(fmt=fmt)
        y_plain = plain.apply(layer, ref.fake_quant_per_token_int8(x))
        assert torch.equal(y.view(torch.uint16), y_plain.view(torch.uint16))


def test_qkv_and_merged_loaders_place_every_shard():
    _gpu_env()
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
    )

    dev = "cuda"
    k, group = 768, 256
    method = M.FractionalQ4LinearMethod()
    # q: 2 heads x 128, k/v: 1 head x 128 -> fused N = 384.
    qkv = QKVParallelLinear(k, 128, 2, 1, bias=False, quant_config=None, prefix="t.qkv")
    qkv.quant_method = method
    method.create_weights(
        qkv, k, [256, 128, 128], k, 384, torch.bfloat16, weight_loader=qkv.weight_loader
    )
    parts = {}
    for shard, rows in (("q", 256), ("k", 128), ("v", 128)):
        parts[shard] = _rand_pack(rows, k, group, dev, "fractional")
        _load(qkv, parts[shard], shard)
    method.process_weights_after_loading(qkv)
    fused = torch.cat([parts[s]["weight_packed"] for s in "qkv"])
    assert torch.equal(qkv.weight_packed.data, fused)
    x = torch.randn(5, k, device=dev).bfloat16()
    want = torch.nn.functional.linear(
        x, torch.cat([_dense(parts[s], "fractional") for s in "qkv"])
    )
    assert _bf16_ulp_rel(method.apply(qkv, x), want) <= 2**-7

    # gate/up: two shards of 256 rows.
    merged = MergedColumnParallelLinear(
        k, [256, 256], bias=False, quant_config=None, prefix="t.gate_up"
    )
    merged.quant_method = method
    method.create_weights(
        merged,
        k,
        [256, 256],
        k,
        512,
        torch.bfloat16,
        weight_loader=merged.weight_loader,
    )
    gate, up = (
        _rand_pack(256, k, group, dev, "fractional"),
        _rand_pack(256, k, group, dev, "fractional"),
    )
    _load(merged, gate, 0)
    _load(merged, up, 1)
    method.process_weights_after_loading(merged)
    assert torch.equal(
        merged.weight_packed.data,
        torch.cat([gate["weight_packed"], up["weight_packed"]]),
    )
    want = torch.nn.functional.linear(
        x, torch.cat([_dense(gate, "fractional"), _dense(up, "fractional")])
    )
    assert _bf16_ulp_rel(method.apply(merged, x), want) <= 2**-7


def test_embedding_method_matches_reference_rows():
    _gpu_env()
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    dev = "cuda"
    vocab, k = 128, 512
    layer = VocabParallelEmbedding(vocab, k)
    method = M.FractionalQ4EmbeddingMethod()
    layer.quant_method = method
    method.create_weights(
        layer, k, [vocab], k, vocab, torch.bfloat16, weight_loader=layer.weight_loader
    )
    tensors = _rand_pack(vocab, k, 256, dev, "fractional")
    _load(layer, tensors)
    ids = torch.tensor([[5, 0, 127], [3, 3, 64]], device=dev)
    out = layer.quant_method.embedding(layer, ids)
    want = ref.packed_embedding(
        ids, tensors["weight_packed"], tensors["weight_scale"], tensors["weight_offset"]
    )
    assert torch.equal(out.view(torch.uint16), want.view(torch.uint16))


def test_vision_qkv_splits_qk_affine_and_v_int8():
    _gpu_env()
    from vllm.model_executor.layers.linear import QKVParallelLinear

    dev = "cuda"
    k = 512
    method = M.FractionalQ4VisionQKVMethod()
    layer = QKVParallelLinear(
        k, 64, 24, 24, bias=True, quant_config=None, prefix="v.attn.qkv"
    )
    layer.quant_method = method
    method.create_weights(
        layer,
        k,
        [1536, 1536, 1536],
        k,
        4608,
        torch.bfloat16,
        weight_loader=layer.weight_loader,
    )
    n = 1536
    q = _rand_pack(n, k, 32, dev, "affine")
    kk = _rand_pack(n, k, 32, dev, "affine")
    v = _rand_pack(n, k, 32, dev, "int8")

    def load(param_name, tensor, shard=None):
        # The checkpoint mapper tags each q/k/v tensor with its shard id.
        param = getattr(layer, param_name)
        loaded = tensor.cpu()
        loaded.shard_id = shard
        if param_name == "bias":
            layer.weight_loader(param, loaded)
        else:
            param.weight_loader(param, loaded)

    for shard, tensors in (("q", q), ("k", kk)):
        for name in ("weight_packed", "weight_scale", "weight_min"):
            load(name, tensors[name], shard)
    load("weight", v["weight_packed"], "v")
    load("weight_scale", v["weight_scale"], "v")
    bias = torch.randn(4608, device=dev).bfloat16()
    load("bias", bias)
    layer.cuda()
    method.process_weights_after_loading(layer)
    assert torch.equal(
        layer.weight_packed.data, torch.cat([q["weight_packed"], kk["weight_packed"]])
    )
    assert torch.equal(layer.weight.data, v["weight_packed"])

    x = torch.randn(29, k, device=dev).bfloat16()
    y = method.apply(layer, x, bias)
    want_qk = torch.nn.functional.linear(
        x, torch.cat([_dense(q, "affine"), _dense(kk, "affine")]), bias[: 2 * n]
    )
    want_v = torch.nn.functional.linear(x, _dense(v, "int8"), bias[2 * n :])
    assert y.shape == (29, 4608)
    assert _bf16_ulp_rel(y[:, : 2 * n], want_qk) <= 2**-7
    assert _bf16_ulp_rel(y[:, 2 * n :], want_v) <= 2**-7


def test_eager_chain_oracle_equals_kernel_operands():
    _gpu_env()
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    dev = "cuda"
    k, n = 768, 192
    tensors = _rand_pack(n, k, 256, dev, "fractional")
    x = torch.randn(13, k, device=dev).bfloat16()

    def run(eager):
        M.EAGER_CHAIN = eager
        try:
            method = M.FractionalQ4LinearMethod()
            layer = ColumnParallelLinear(
                k, n, bias=False, quant_config=None, prefix="o.proj"
            )
            layer.quant_method = method
            method.create_weights(
                layer, k, [n], k, n, torch.bfloat16, weight_loader=layer.weight_loader
            )
            _load(layer, tensors)
            method.process_weights_after_loading(layer)
            return method.apply(layer, x).clone()
        finally:
            M.EAGER_CHAIN = False

    assert _bf16_ulp_rel(run(True), run(False)) <= 2**-7
