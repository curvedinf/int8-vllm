# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx908 QAD W4A8 kernels against the torch reference (GPU, ROCm only)."""

import pytest
import torch

from vllm.model_executor.layers.quantization.fractional_q4 import reference as ref
from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip is not None),
    reason="needs a ROCm GPU",
)


def _mfma_pos(length: int, k0: int, k: int) -> torch.Tensor:
    """For each column k of the slice [k0, k0 + length): where the MFMA-order
    codes (w4a8_stream.hip) keep it."""
    kk = torch.arange(length, device="cuda") + k0
    hb = kk // 128 - k0 // 128
    s = (kk % 128) // 16
    kg = (kk % 16) // 4
    return hb * 128 + kg * 32 + s * 4 + kk % 4


def _quantize_reference(x: torch.Tensor, amax: torch.Tensor | None = None):
    """``ref.quantize_per_token_int8`` with integer codes and the group sums
    of the whole 256-column groups."""
    codes, scale = ref.quantize_per_token_int8(x, amax)
    codes = codes.to(torch.int32)
    k = codes.shape[-1]
    assert k % 256 == 0
    groups = codes.unflatten(-1, (k // 256, 256)).sum(-1)
    return codes, scale.squeeze(-1), groups


@pytest.mark.parametrize(
    "m,k", [(8, 6656), (32, 5120), (64, 1024), (200, 1024), (257, 2048)]
)
def test_quantizer_matches_reference(m: int, k: int):
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(0)
    x = (
        torch.randn(m, k, device="cuda")
        * 10 ** torch.empty(m, 1, device="cuda").uniform_(-5, 4)
    ).bfloat16()
    x[0] = 0  # an all-zero row takes the scale floor
    _, codes_t, scale, gsum = w4a8.quantize(x, 0, k, max(1, (m + 15) // 16))
    rcodes, rscale, rgroups = _quantize_reference(x)
    # codes_t[m, pos(k)] = codes[m, k] with pos(k) = hb * 128 + kg * 32 + s * 4 + b
    codes = codes_t[:, _mfma_pos(k, 0, k)].int()
    torch.testing.assert_close(codes, rcodes.to(torch.int32), atol=0, rtol=0)
    assert torch.equal(scale.view(torch.int16), rscale.half().view(torch.int16))
    torch.testing.assert_close(gsum[:, :m].t(), rgroups.to(torch.int32), atol=0, rtol=0)
    assert (gsum[:, m:] == 0).all()


@pytest.mark.parametrize(
    "m,k0,length",
    [
        (8, 0, 6656),
        (16, 4992, 4992),
        (32, 0, 6656),
        (32, 14976, 4992),
        (64, 1024, 1024),
    ],
)
def test_quantizer_shard_uses_the_full_row_amax(m: int, k0: int, length: int):
    """A row shard quantized with the row's amax has the full-row codes
    on its slice."""
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(1)
    k = 19968
    x = (
        torch.randn(m, k, device="cuda")
        * 10 ** torch.empty(m, 1, device="cuda").uniform_(-3, 3)
    ).bfloat16()
    rcodes, rscale, rgroups = _quantize_reference(x)
    # the rank's input is the slice itself
    xs = x[:, k0 : k0 + length].contiguous()
    amax, gsum = w4a8.quantize_amax(xs, k0, length, max(1, (m + 15) // 16))
    torch.testing.assert_close(amax, xs.float().abs().amax(-1), atol=0, rtol=0)
    full_amax = x.float().abs().amax(-1)
    _, codes_t, scale, gsum = w4a8.quantize_with(
        xs, k0, length, max(1, (m + 15) // 16), full_amax, gsum
    )
    # the slice's codes, in k order
    kk = torch.arange(length, device="cuda") + k0
    hb = kk // 128 - k0 // 128
    s = (kk % 128) // 16
    kg = (kk % 16) // 4
    pos = hb * 128 + kg * 32 + s * 4 + kk % 4
    got = codes_t[:, pos].int()
    torch.testing.assert_close(
        got, rcodes[:, k0 : k0 + length].to(torch.int32), atol=0, rtol=0
    )
    assert torch.equal(scale.view(torch.int16), rscale.half().view(torch.int16))
    # group sums cover the slice: a whole group equals the reference,
    # a half group is its own part
    g0 = k0 // 256
    for g in range(gsum.shape[0]):
        lo, hi = max(k0, (g0 + g) * 256), min(k0 + length, (g0 + g) * 256 + 256)
        want = rcodes[:, lo:hi].sum(-1).to(torch.int32)
        torch.testing.assert_close(gsum[g, :m], want, atol=0, rtol=0)


def _reference_outputs(
    codes: torch.Tensor,
    scale: torch.Tensor,
    weight_packed: torch.Tensor,
    ws: torch.Tensor,
    wo: torch.Tensor,
    k0: int,
    length: int,
):
    """Exact result in float64 with Meta's bound (Meta's check_linear)."""
    n = weight_packed.shape[0]
    q = ref.unpack_uint4(weight_packed).double()  # [N, K] codes
    m = codes.shape[0]
    g0, ng = k0 // 256, length // 256 + (1 if k0 % 256 else 0)
    a = codes.double()
    ex = torch.zeros(m, n, dtype=torch.float64, device=codes.device)
    res = torch.zeros(m, n, dtype=torch.float64, device=codes.device)
    for g in range(ng):
        lo, hi = max(k0, (g0 + g) * 256), min(k0 + length, (g0 + g) * 256 + 256)
        sl = slice(lo, hi)
        acodes = a[:, lo - k0 : hi - k0]
        dot = acodes @ q[:, sl].T
        asum = acodes.sum(-1)
        s = ws[:, g0 + g].double()
        o = wo[:, g0 + g].double()
        ex += (dot + o * asum[:, None]) * s
        res += asum.abs()[:, None] * (s * (o + 8)).abs()
    ex *= scale.double()[:, None]
    res *= scale.double()[:, None]
    colmax = ex.abs().amax(0)
    bound = ex.abs() * 2**-8 + res * 2**-21 + colmax[None, :] * 2**-16
    return ex, bound


@pytest.mark.parametrize(
    "m,n,k,k0,length",
    [
        (1, 64, 256, 0, 256),
        (8, 9984, 6656, 0, 6656),
        (16, 128, 512, 0, 512),
        (32, 192, 768, 0, 768),
        (32, 6656, 19968, 4992, 4992),  # TP4 down_proj, odd rank: starts inside a group
        (32, 6656, 19968, 14976, 4992),  # and ends inside one
        (20, 100, 1024, 384, 640),  # both edges inside a block
        (64, 130, 2048, 1024, 1024),
        (32, 1280, 6656, 0, 6656),  # the TP4 q shard, narrow: split-K
    ],
)
def test_stream_gemm_within_metas_bound(m: int, n: int, k: int, k0: int, length: int):
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(2)
    packed = torch.randint(
        0, 256, (n, k // 2), dtype=torch.uint8, device="cuda"
    )  # canonical
    ws = (torch.rand(n, k // 256, device="cuda") * 0.08 + 0.004).half()
    wo = (torch.rand(n, k // 256, device="cuda") * 2 - 1).half()
    g0, ng = k0 // 256, w4a8.touched_groups(k0, length)  # the groups the shard touches
    so = w4a8.pack_scales(ws[:, g0 : g0 + ng], wo[:, g0 : g0 + ng])
    qk = w4a8.pack_linear_layout(packed)
    b0, b1 = w4a8.shard_blocks(k0, length)
    x = (
        torch.randn(m, length, device="cuda")
        * 10 ** torch.empty(m, 1, device="cuda").uniform_(-2, 3)
    ).bfloat16()
    mt = 1 if m <= 16 else (2 if m <= 32 else 4)
    _, codes_t, scale, gsum = w4a8.quantize(x, k0, length, mt)
    codes = codes_t[
        :, _mfma_pos(length, k0, k)
    ].int()  # the natural-order codes for the reference
    ex, bound = _reference_outputs(codes, scale, packed, ws, wo, k0, length)
    for split in (1, 2, 4):
        y = w4a8.gemm_stream(
            codes_t, scale, gsum, qk[:, b0:b1].contiguous(), so, k0, split, mt
        )
        bad = ((y.double() - ex).abs() > bound).sum().item()
        assert bad == 0, f"split={split}: {bad} outputs outside Meta's bound"


@pytest.mark.parametrize(
    "m,n,k,k0,length",
    [
        (128, 384, 6656, 0, 6656),
        (200, 300, 512, 0, 512),
        (257, 257, 768, 0, 768),
        (200, 300, 19968, 4992, 4992),  # TP4 down_proj shard, odd rank
        (129, 257, 1024, 384, 640),  # both edges inside a block
    ],
)
def test_tile_gemm_within_metas_bound(m: int, n: int, k: int, k0: int, length: int):
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(3)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    ws = (torch.rand(n, k // 256, device="cuda") * 0.08 + 0.004).half()
    wo = (torch.rand(n, k // 256, device="cuda") * 2 - 1).half()
    g0, ng = k0 // 256, w4a8.touched_groups(k0, length)
    so = w4a8.pack_scales(ws[:, g0 : g0 + ng], wo[:, g0 : g0 + ng])
    x = (
        torch.randn(m, length, device="cuda")
        * 10 ** torch.empty(m, 1, device="cuda").uniform_(-2, 3)
    ).bfloat16()
    codes, _, scale, _ = w4a8.quantize(x, k0, length, (m + 15) // 16)
    ex, bound = _reference_outputs(codes.int(), scale, packed, ws, wo, k0, length)
    b0, b1 = w4a8.shard_blocks(k0, length)
    qk = w4a8.pack_linear_layout(packed)[:, b0:b1].contiguous()
    y = w4a8.gemm_tile(codes, scale, qk, so, k0)
    bad = ((y.double() - ex).abs() > bound).sum().item()
    assert bad == 0, f"{bad} outputs outside Meta's bound"


def _kernel_layer(weight_packed: torch.Tensor, so: torch.Tensor, parts=None):
    """What ``_kernel_linear`` reads from a full-row layer at TP1."""
    from types import SimpleNamespace

    return SimpleNamespace(
        fq4_k_offset=0,
        fq4_row_parallel=False,
        weight_packed=weight_packed,
        fq4_so=so,
        fq4_stream_parts=parts,
    )


@pytest.mark.parametrize(
    ("k0", "length"),
    [
        (0, 6656),  # a full row: whole groups
        (0, 4992),  # starts on a group boundary and ends inside one: a half group last
        (0, 128),
        (128, 128),  # starts and ends inside groups
        (384, 128),  # one whole group, not the first
        (128, 256),  # halves of two groups
    ],
)
def test_quantizer_group_sums_cover_every_touched_group(k0: int, length: int):
    """Every group of the whole row that the slice touches has its row in the
    group sums -- the sum of the slice's codes in it, a partial group at
    either end included -- on both paths:

    - the fused quantizer (M >= 128: one wavefront a row), which writes them;
    - pass 1 then pass 2, the row-shard path of every batch: with several
      wavefronts a row pass 1 promises a zeroed buffer ready for pass 2 and
      pass 2 adds into it; with one wavefront a row (every batch of 64 rows and
      more) pass 2 stores every group of every row itself and pass 1 leaves the
      buffer alone. The test hands pass 1 a buffer that holds other numbers.

    The first version counted ``length // 256`` groups and dropped a half
    group at the end of a slice that began on a group boundary (rank 0's
    down_proj slice, 4992 columns): the fused path left that row unwritten,
    and on the two-pass path only a later ``zero_()`` outside the kernels
    kept it clean."""
    if not torch.cuda.is_available():
        pytest.skip("needs one GPU")
    assert w4a8.available(), str(w4a8.last_error())[-400:]
    torch.manual_seed(7)
    groups = w4a8.touched_groups(k0, length)
    first = k0 // 256  # the whole row's groups are counted from its start

    def check(gsum, codes, m, what):
        assert gsum.shape == (groups, gsum.shape[1])
        for j in range(groups):
            lo = max(k0, 256 * (first + j))
            hi = min(k0 + length, 256 * (first + j + 1))
            assert torch.equal(
                gsum[j, :m], codes[:, lo - k0 : hi - k0].sum(-1, dtype=torch.int32)
            ), f"{what}: group {j} of the slice [{k0}, {k0 + length})"
            assert torch.equal(gsum[j, m:], torch.zeros_like(gsum[j, m:])), (
                f"{what}: the padded rows of group {j}"
            )

    # the fused path
    m = 128
    x = (
        (torch.randn(m, length) * 10.0 ** torch.empty(m, 1).uniform_(-2.0, 2.0))
        .to(torch.bfloat16)
        .cuda()
    )
    codes, codes_t, scale, gsum = w4a8.quantize(x, k0, length, m // 16)
    check(gsum, codes, m, "fused")

    # the two-pass path, on buffers that hold other numbers: one wavefront a row
    # (M >= 64, the verify shape), then several (a small batch: zeroed by the caller)
    for m, mt in ((64, 4), (4, 1)):
        x = x[:m].contiguous()
        rows = 16 * mt
        wpr = w4a8._wavefronts_per_row(m, length)
        amax = torch.full((m,), 777.0, dtype=torch.float32, device=x.device)
        if wpr > 1:
            amax.zero_()
        gsum = torch.full((groups, rows), 12345, dtype=torch.int32, device=x.device)
        w4a8._ext().act_quant_amax(x, k0, length, amax, gsum, rows, wpr, 1, 0)
        assert torch.equal(amax, x.float().abs().amax(-1)), (
            "pass 1: the slice's amax a row"
        )
        if wpr > 1:
            assert torch.equal(gsum, torch.zeros_like(gsum)), (
                "pass 1 zeroes every touched group"
            )
        else:
            assert torch.equal(gsum, torch.full_like(gsum, 12345)), (
                "one wavefront a row: pass 1 leaves the group sums alone"
            )
        codes, codes_t, scale, gsum2 = w4a8.quantize_with(x, k0, length, mt, amax, gsum)
        assert gsum2 is gsum
        check(gsum, codes, m, "two-pass")


@pytest.mark.parametrize("m", [64, 128])
@pytest.mark.parametrize(("k0", "length"), [(0, 1024), (0, 4992), (4992, 4992)])
def test_quantizer_publishes_its_amax_into_an_exchange_buffer(
    m: int, k0: int, length: int
):
    """The row-amax exchange in two kernels: pass 1 writes this rank's amax
    into its column of a [M, ranks] buffer and leaves the other columns alone.
    The all-reduce of the ranks' buffers (each nonzero in its own column only,
    so the sum is exact) leaves one rank's slice amax in each column, and pass
    2 takes the row's maximum over them: the codes and the scale are those of
    the same slice quantized with the row's amax given directly."""
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(13)
    world = 4
    rank = (
        k0 // length
    )  # this rank's slice is [k0, k0 + length): it publishes into its column
    full = torch.randn(m, world * length, device="cuda").bfloat16()
    pieces = [
        full[:, c * length : (c + 1) * length].float().abs().amax(-1)
        for c in range(world)
    ]
    xs = full[:, k0 : k0 + length].contiguous()
    mt = (m + 15) // 16
    buffer = torch.full((m, world), 7.0, dtype=torch.float32, device="cuda")
    amax, gsum = w4a8.quantize_amax(xs, k0, length, mt, publish=(buffer, rank))
    assert amax is buffer
    assert torch.equal(buffer[:, rank], pieces[rank])
    for c in range(world):
        if c != rank:
            assert torch.equal(buffer[:, c], torch.full((m,), 7.0, device="cuda"))
    # the all-reduce of the ranks' buffers, each with its own column published
    reduced = torch.zeros_like(buffer)
    for c in range(world):
        mine = torch.zeros_like(buffer)
        mine[:, c] = pieces[c]
        reduced += mine
    for c in range(world):
        assert torch.equal(reduced[:, c], pieces[c])
    codes, codes_t, scale, gsum2 = w4a8.quantize_with(xs, k0, length, mt, reduced, gsum)
    assert gsum2 is gsum
    gsum_ref = torch.zeros_like(gsum)
    row_amax = torch.stack(pieces, -1).amax(-1)
    ref = w4a8.quantize_with(xs, k0, length, mt, row_amax, gsum_ref)
    for got, want in zip((codes, codes_t, scale, gsum2), ref):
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
        assert torch.equal(a, b)


@pytest.mark.parametrize("m", [16, 64, 128, 2048])
def test_fused_columns_are_the_separate_gemms_bit_for_bit(m: int):
    """The attention's qkv projection (N = 1280) and output gate (N = 1024 at
    TP4) share one GEMM. A part's split is Meta's for its own N (4 and 8), on
    the tile GEMM (M > 64) as on the weight-streaming GEMM (M <= 64), so the
    joined layer runs the parts as the two layers did and a column's
    arithmetic does not depend on the other columns of its GEMM."""
    from vllm.model_executor.layers.quantization.fractional_q4 import methods

    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(5)
    k = 6656
    layers = []
    for n in (1280, 1024):
        packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
        ws = (torch.rand(n, k // 256, device="cuda") * 0.08 + 0.004).half()
        wo = (torch.rand(n, k // 256, device="cuda") * 2 - 1).half()
        layers.append(
            _kernel_layer(w4a8.pack_linear_layout(packed), w4a8.pack_scales(ws, wo))
        )
    x = (
        torch.randn(m, k, device="cuda")
        * 10 ** torch.empty(m, 1, device="cuda").uniform_(-2, 3)
    ).bfloat16()
    separate = torch.cat(
        [methods._kernel_linear(x, layer, None) for layer in layers], dim=-1
    )
    w = torch.cat([layer.weight_packed for layer in layers]).contiguous()
    so = torch.cat([layer.fq4_so for layer in layers], dim=1).contiguous()
    fused = _kernel_layer(
        w,
        so,
        parts=[
            (w[:1280], so[:, :1280].contiguous()),
            (w[1280:], so[:, 1280:].contiguous()),
        ],
    )
    joined = methods._kernel_linear(x, fused, None)
    assert torch.equal(joined.view(torch.uint16), separate.view(torch.uint16))
    # the tile GEMM alone (M > 64): each part with Meta's split of its own N
    if m > 64:
        codes, _, scale, _ = w4a8.quantize(x, 0, k, (m + 15) // 16)
        splits = [w4a8.split_k(n_, k, 0) for n_ in (1280, 1024)]
        assert splits == [4, 8]
        one = torch.cat(
            [
                w4a8.gemm_tile(
                    codes, scale, w[:1280], so[:, :1280].contiguous(), 0, splits[0]
                ),
                w4a8.gemm_tile(
                    codes, scale, w[1280:], so[:, 1280:].contiguous(), 0, splits[1]
                ),
            ],
            dim=-1,
        )
        assert torch.equal(one.view(torch.uint16), separate.view(torch.uint16))


@pytest.mark.parametrize(
    "n,k_full,k0,length",
    [
        (1280, 6656, 0, 6656),  # qkv at TP4
        (1024, 6656, 0, 6656),  # the output gate
        (6656, 4096, 0, 1024),  # o_proj at TP4
        (6656, 19968, 4992, 4992),  # down_proj at TP4, odd rank
    ],
)
def test_a_row_s_value_does_not_depend_on_the_batch_it_sits_in(
    n: int, k_full: int, k0: int, length: int
):
    """The same rows through the weight-streaming GEMM (M <= 64: a decode
    batch) and the tile GEMM (M > 64: a decode batch of 128 or 256 rows, a
    prefix-cache tail, a 512- or a 2048-token chunk) are bit for bit the same
    at every M: the split is a function of the GEMM's shape alone. With the
    split chosen from M (up to six at a small M, one at a large one) the first
    eight rows came out 0.1-0.4 BF16 units apart between 8 and 1487 rows."""
    from vllm.model_executor.layers.quantization.fractional_q4 import methods

    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(11)
    packed = torch.randint(0, 256, (n, k_full // 2), dtype=torch.uint8, device="cuda")
    ws = (torch.rand(n, k_full // 256, device="cuda") * 0.08 + 0.004).half()
    wo = ((torch.rand(n, k_full // 256, device="cuda") * 2 - 1) * 4).half()
    g0, ng = k0 // 256, w4a8.touched_groups(k0, length)
    b0, b1 = (0, k_full // 2) if length == k_full else w4a8.shard_blocks(k0, length)
    layer = _kernel_layer(
        w4a8.pack_linear_layout(packed)[:, b0:b1].contiguous(),
        w4a8.pack_scales(ws[:, g0 : g0 + ng], wo[:, g0 : g0 + ng]),
    )
    x = (torch.randn(2048, length, device="cuda") * 3).bfloat16()
    want = methods._kernel_linear(x[:8], layer, None)
    for m in (16, 32, 64, 65, 79, 128, 256, 512, 1487, 2048):
        got = methods._kernel_linear(x[:m], layer, None)[:8]
        assert torch.equal(got.view(torch.uint16), want.view(torch.uint16)), m


def test_fuse_columns_joins_two_processed_layers():
    """``_fuse_columns`` runs in the second layer's post-load step: the first
    layer gets both packed weights, the row range of the second's, and the
    two parts the weight-streaming GEMM runs."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.fractional_q4 import methods

    first = SimpleNamespace(
        weight_packed=torch.arange(6, dtype=torch.uint8).view(2, 3),
        fq4_so=torch.arange(8, dtype=torch.int32).view(2, 4),
        weight_scale=torch.zeros(2, 2),
        weight_offset=torch.zeros(2, 2),
    )
    second = SimpleNamespace(
        weight_packed=10 + torch.arange(9, dtype=torch.uint8).view(3, 3),
        fq4_so=100 + torch.arange(8, dtype=torch.int32).view(2, 4),
        weight_scale=torch.zeros(3, 2),
        weight_offset=torch.zeros(3, 2),
        fq4_format="fractional",
        fq4_fuse_with=first,
    )
    methods._fuse_columns(second)
    assert second.fq4_fuse_with is None
    assert first.fq4_fused_rows == (2, 5)
    assert torch.equal(
        first.weight_packed.data,
        torch.tensor(
            [[0, 1, 2], [3, 4, 5], [10, 11, 12], [13, 14, 15], [16, 17, 18]],
            dtype=torch.uint8,
        ),
    )
    assert first.fq4_so.shape == (2, 8)
    assert first.fq4_so[0, 7] == 103 and first.fq4_so[1, 7] == 107
    (w1, so1), (w2, so2) = first.fq4_stream_parts
    assert w1.shape == (2, 3) and w2.shape == (3, 3) and so1.is_contiguous()
    assert so2.is_contiguous() and so2.tolist() == [
        [2, 3, 100, 101, 102, 103],
        [6, 7, 104, 105, 106, 107],
    ]
    for name in ("weight_packed", "fq4_so", "weight_scale", "weight_offset"):
        assert not hasattr(second, name)
    # without the kernels' packed state the two layers stay as they are
    third = SimpleNamespace(weight_packed=torch.ones(1, 3), fq4_fuse_with=first)
    methods._fuse_columns(third)
    assert third.fq4_fuse_with is None
    assert torch.equal(third.weight_packed, torch.ones(1, 3))
    assert first.fq4_fused_rows == (2, 5)


@pytest.mark.parametrize("scale", [0.01, 1.0, 30.0])
@pytest.mark.parametrize(
    "f", [9984, 9986]
)  # eight elements a thread; a width that takes the scalar kernel
def test_silu_mul_is_the_eager_order(scale: float, f: int):
    """Meta's default gate/up epilogue is ``F.silu(gate) * up``: SiLU rounded
    to BF16 before the product (not vLLM's single-rounded SiluAndMul)."""
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(4)
    gate_up = (torch.randn(512, 2 * f, device="cuda") * scale).bfloat16()
    gate, up = gate_up.chunk(2, -1)
    y = w4a8.silu_mul(gate_up)
    want = torch.nn.functional.silu(gate) * up
    assert torch.equal(y.view(torch.uint16), want.view(torch.uint16))


@pytest.mark.parametrize("split", [1, 2, 4, 16])
@pytest.mark.parametrize(
    "m,n,k,k0,length",
    [
        (8, 9984, 6656, 0, 6656),
        (32, 6656, 19968, 4992, 4992),
        (1, 257, 1024, 0, 1024),
        (16, 130, 2048, 1024, 1024),
        (200, 300, 19968, 4992, 4992),
        (512, 384, 6656, 0, 6656),
        (17, 384, 6656, 0, 6656),  # narrow: every SPLIT_K round order
        (
            128,
            1280,
            6656,
            0,
            6656,
        ),  # q/k/v at the verify shape; split 12 has empty splits
        (128, 6656, 1024, 0, 1024),  # o_proj at the verify shape
        (128, 6656, 19968, 4992, 4992),  # down_proj at the verify shape, odd rank
    ],
)
def test_kernels_equal_the_inference_oracle_bit_for_bit(
    m: int, n: int, k: int, k0: int, length: int, split: int
):
    """``reference.inference_linear`` reproduces the kernels' FP32 arithmetic
    exactly (each step exact in float64, rounded once to FP32), including the
    split-K round order (each split's partial is scaled by the token scale
    before the ordered FP32 sum, as in Meta's splitk_reduce): every output is
    the same BF16 value."""
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(11)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    ws = (torch.rand(n, k // 256, device="cuda") * 0.08 + 0.004).half()
    wo = ((torch.rand(n, k // 256, device="cuda") * 2 - 1) * 4).half()
    x = (torch.randn(m, length, device="cuda") * 3).bfloat16()
    mt = (1 if m <= 16 else 2 if m <= 32 else 4) if m <= 64 else (m + 15) // 16
    codes, codes_t, scale, gsum = w4a8.quantize(x, k0, length, mt)
    g0, ng = k0 // 256, w4a8.touched_groups(k0, length)
    so = w4a8.pack_scales(ws[:, g0 : g0 + ng], wo[:, g0 : g0 + ng])
    b0, b1 = w4a8.shard_blocks(k0, length)
    qk = w4a8.pack_linear_layout(packed)[:, b0:b1].contiguous()
    want = ref.inference_linear(
        x, packed, ws, wo, k_offset=k0, length=length, split=split
    )
    if m <= 64:
        y = w4a8.gemm_stream(codes_t, scale, gsum, qk, so, k0, split, mt)
    else:
        y = w4a8.gemm_tile(codes, scale, qk, so, k0, split)
    assert torch.equal(y.view(torch.uint16), want.view(torch.uint16))


@pytest.mark.parametrize("m", [4, 16])
def test_shard_quantize_small_batch_takes_the_column_max(monkeypatch, m: int):
    """``_shard_quantize`` below 64 rows (several wavefronts a row, a decode
    step): pass 1's slice amax goes to this rank's column of the exchange
    matrix, the all-reduce brings every rank's, and pass 2 takes the row's
    maximum over the columns itself -- the slice's codes under the full-row
    amax, with no ``amax(-1)`` launch. The four ranks are simulated."""
    if not w4a8.available():
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.fractional_q4 import methods as M

    torch.manual_seed(1)
    k, length = 19968, 4992
    assert w4a8._wavefronts_per_row(m, length) != 1  # the small-batch path
    x = (
        torch.randn(m, k, device="cuda")
        * 10 ** torch.empty(m, 1, device="cuda").uniform_(-3, 3)
    ).bfloat16()
    rcodes, rscale, _ = _quantize_reference(x)
    slices = {r: x[:, r * length : (r + 1) * length].contiguous() for r in range(4)}
    amaxes = {r: slices[r].float().abs().amax(-1) for r in range(4)}
    for rank in range(4):
        monkeypatch.setattr(
            M,
            "get_tp_group",
            lambda rank=rank: SimpleNamespace(world_size=4, rank=rank),
        )

        def all_reduce(view, rank=rank):
            # this rank's slice amax is in its column (a rank writes no other)
            assert torch.equal(view[:, rank], amaxes[rank]), rank
            return torch.stack([amaxes[c] for c in range(4)], dim=1).contiguous()

        monkeypatch.setattr(M, "tensor_model_parallel_all_reduce", all_reduce)
        codes, _, scale, _ = M._shard_quantize(
            slices[rank], rank * length, length, max(1, (m + 15) // 16), None
        )
        lo, hi = rank * length, (rank + 1) * length
        torch.testing.assert_close(
            codes.int(), rcodes[:, lo:hi].to(torch.int32), atol=0, rtol=0
        )
        assert torch.equal(scale.view(torch.int16), rscale.half().view(torch.int16))
