# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx908 QAD W4A8 kernels for the Muse Glimmer 1.5 target (HIP, JIT-compiled).

Meta's inference kernels for the ``q4_zpf16_a8`` linears: a per-token INT8
activation quantizer bit-equal to ``int8_act_quant``, a weight-streaming GEMM
for M <= 64 (decode) and a tile GEMM for M > 64, all on the packed checkpoint
weights with Meta's numerics (exact INT32 dot per 256-group, FP32 group math,
BF16 output). The kernels are compiled once per source revision into torch's
extension cache with ``torch.utils.cpp_extension``.

    y = w4a8_linear(x2, weight_packed, so, k0, split)

with ``x2`` the BF16 [M, L] activations of this rank's K slice.

``so`` is the INT32 [G][N] packing of the checkpoint's FP16 scale and offset
(``pack_scales``). ``VLLM_GLMIMMER_W4A8=0`` disables the kernels (the caller
then takes its fallback).
"""

import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENABLED = os.environ.get("VLLM_GLMIMMER_W4A8", "1") != "0"
_EXT = None
_LOAD_ERROR: Exception | None = None
_HERE = Path(__file__).resolve().parent / "kernels"


def available() -> bool:
    """Whether the HIP kernels are enabled and compiled for this GPU."""
    return _ENABLED and _ext() is not None


def _ext():
    global _EXT, _LOAD_ERROR
    if not _ENABLED:
        return None
    if _EXT is None and _LOAD_ERROR is None:
        try:
            _EXT = _compile()
        except Exception as exc:  # build or import failure: fall back, say why once
            _LOAD_ERROR = exc
        if _EXT is not None:
            logger.info(
                "glimmer15 target linears: gfx908 QAD W4A8 kernels active (Meta's "
                "q4_zpf16_a8 inference numerics; JIT extension vllm_glimmer_w4a8)"
            )
        else:
            logger.warning(
                "glimmer15 target linears: gfx908 QAD W4A8 kernels unavailable, "
                "using the fallback GEMM: %s",
                _LOAD_ERROR,
            )
    return _EXT


def _compile():
    global _LOAD_ERROR
    import shutil
    import sysconfig

    import torch.utils.cpp_extension as cpp_extension

    # hipcc needs ninja; a server started without the venv's bin dir on PATH
    # (systemd units) still finds it next to the interpreter.
    if shutil.which("ninja") is None:
        os.environ["PATH"] = (
            sysconfig.get_path("scripts") + os.pathsep + os.environ.get("PATH", "")
        )

    # The GCN name (gfx908) is the only exact architecture identifier torch
    # reports on ROCm; get_device_capability() gives (9, 0) for every gfx90 part.
    # e.g. "gfx908:sramecc+:xnack-": the kernels are written for gfx908 only
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
    if not arch.startswith("gfx"):
        major, minor = torch.cuda.get_device_capability()
        arch = f"gfx{major}{minor}"
    arch = arch.split(":")[0]
    if arch != "gfx908":
        _LOAD_ERROR = RuntimeError(
            f"the QAD W4A8 kernels are written for gfx908, not {arch}"
        )
        return None
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    return cpp_extension.load(
        name="vllm_glimmer_w4a8",
        sources=[
            str(_HERE / "bindings.cpp"),
            str(_HERE / "int8_act_quant.hip"),
            str(_HERE / "rms_norm.hip"),
            str(_HERE / "silu_mul.hip"),
            str(_HERE / "w4a8_stream.hip"),
            str(_HERE / "w4a8_tile.hip"),
        ],
        extra_cflags=["-O2", "-Wno-attributes"],
        extra_cuda_cflags=["-O2", "-Wno-attributes"],
        verbose=False,
    )


def last_error() -> Exception | None:
    return _LOAD_ERROR


def pack_scales(scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """INT32 [G][N]: the FP16 scale in the low half, the FP16 offset in the high."""
    so = offset.view(torch.int16).to(torch.int32) << 16
    so |= scale.view(torch.int16).to(torch.int32) & 0xFFFF
    return so.t().contiguous()


def pack_linear_layout(qdata: torch.Tensor) -> torch.Tensor:
    """Canonical uint4 codes (element 2m in the low nibble of byte m, the
    checkpoint's ``low_nibble_even_col``) -> the linear kernel layout of Meta's
    ``pack_q4_zpf16_linear``: within each 256-element block of K, byte j holds
    code j in its low nibble and code j + 128 in its high nibble. A nibble
    permutation: same dtype, size, groups and values."""
    n, half_k = qdata.shape
    block = 256
    assert half_k % (block // 2) == 0, f"K = {half_k * 2} is not a multiple of {block}"
    codes = torch.stack(((qdata & 15), (qdata >> 4)), -1).reshape(n, -1, block)
    return (codes[..., : block // 2] | (codes[..., block // 2 :] << 4)).reshape(
        n, half_k
    )


def shard_blocks(k0: int, length: int) -> tuple[int, int]:
    """Byte range of the linear-kernel-layout rows that holds the codes
    [k0, k0 + length) (both multiples of 128): whole 256-code blocks, so a
    shard that starts or ends inside a block shares that block's 128 bytes
    with its neighbouring rank."""
    assert k0 % 128 == 0 and length % 128 == 0
    b0 = 128 * ((k0 // 128) >> 1)
    b1 = 128 * (((k0 + length) // 128 - 1) >> 1) + 128
    return b0, b1


def touched_groups(k0: int, length: int) -> int:
    """Full-row 256-groups a K slice that starts on a 128-column boundary touches."""
    return (length // 128 + (k0 // 128 & 1) + 1) // 2


# Forces SPLIT_K 1 (tests): the unsplit order is what the oracle computes
# unless it is told the split.
_NO_SPLIT = os.environ.get("VLLM_GLMIMMER_NO_SPLIT_K", "0") == "1"
_TILE_CUS = 120  # CUs a card has: one wave of tile-GEMM blocks
# VLLM_FRACTIONAL_Q4_TILE_SPLIT=0 keeps the tile GEMM unsplit (the A/B switch; the
# streaming GEMM's split is Meta's and stays)
_TILE_SPLIT = os.environ.get("VLLM_FRACTIONAL_Q4_TILE_SPLIT", "1") != "0"


# The fused quantizer holds a row's pieces in registers between its amax and its codes:
# 64 lanes x 16 pieces of 8 columns.
_FUSED_MAX_COLUMNS = 8192
# Pieces (8 columns) a wavefront holds in one round of loads.
_ROUND_PIECES = 1024


def _wavefronts_per_row(m: int, length: int) -> int:
    """Wavefronts per row in the two-kernel quantizer. A wavefront loads a
    whole round (1024 pieces of 8 columns) whatever it will use, so a row is
    split only when M is too small to fill the card by itself (each wavefront
    then strides the row); from 64 rows on, one wavefront per row."""
    pieces = -(-length // 8)
    rounds = -(-pieces // _ROUND_PIECES)
    if m >= 64:
        return rounds
    return max(rounds, min(16, 1024 // max(m, 1)))


def split_k(n: int, length: int, k0: int) -> int:
    """Meta's SPLIT_K choice for this shape: 1 unless the column blocks would
    leave most of the card idle, then the smallest candidate that spreads them."""
    if _NO_SPLIT:
        return 1
    blocks = (n + 63) // 64
    if blocks >= 80:
        return 1
    groups = touched_groups(k0, length)
    for split in (2, 4, 8, 16):
        if blocks * split >= 80 or split >= groups:
            return min(split, groups)
    return 1


def quantize_amax(
    x2: torch.Tensor,
    k0: int,
    length: int,
    mt: int,
    publish: tuple[torch.Tensor, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 1 on the slice [k0, k0 + length) of each row of ``x2``: the slice's
    amax and a zeroed gsum [G][16 * mt] INT32 ready for pass 2. The amax is a
    fresh [M] FP32 tensor, unless ``publish`` is ``(buffer, column)``: then it
    is written into ``column`` of ``buffer``, a contiguous FP32 [M, C] that a
    tensor-parallel row's amax exchange all-reduces (the other columns are not
    touched), and ``buffer`` is returned as the amax. That asks for one
    wavefront a row: the kernel stores its value, it does not combine."""
    ext = _ext()
    assert ext is not None
    m, _ = x2.shape
    rows = 16 * mt
    wpr = _wavefronts_per_row(m, length)
    cols, col = 1, 0
    if publish is not None:
        amax, col = publish
        assert wpr == 1, "publishing into an exchange buffer takes one wavefront a row"
        assert amax.is_contiguous() and amax.dtype == torch.float32, (
            "the exchange buffer is contiguous FP32"
        )
        assert amax.dim() == 2 and amax.shape[0] == m and 0 <= col < amax.shape[1], (
            "a [M, C] buffer, column < C"
        )
        cols = amax.shape[1]
    else:
        # several wavefronts a row combine with an atomic maximum: a zeroed buffer; one
        # wavefront a row stores its own
        amax = torch.zeros((m,), dtype=torch.float32, device=x2.device)
        if wpr == 1:
            amax = torch.empty((m,), dtype=torch.float32, device=x2.device)
    gsum = torch.empty(
        (touched_groups(k0, length), rows), dtype=torch.int32, device=x2.device
    )
    ext.act_quant_amax(x2, k0, length, amax, gsum, rows, wpr, cols, col)
    return amax, gsum


def quantize_with(
    x2: torch.Tensor,
    k0: int,
    length: int,
    mt: int,
    amax: torch.Tensor,
    gsum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass 2 with the row's amax (the full-row value for a tensor-parallel row
    shard): ``(codes [M, L] INT8, codes_t [M, L] INT8 in MFMA order, scale [M]
    FP16, gsum [G][16 * mt] INT32)``. ``amax`` is [M] FP32, or the all-reduced
    [M, C] exchange buffer ``quantize_amax`` published into: column c then
    holds rank c's slice amax, and pass 2 takes the row's maximum over the
    columns. ``gsum`` is pass 1's, zeroed by it (pass 2 adds into it); omitted,
    one is allocated and zeroed here."""
    ext = _ext()
    assert ext is not None
    m, _ = x2.shape
    rows = 16 * mt
    codes = torch.empty((m, length), dtype=torch.int8, device=x2.device)
    codes_t = torch.empty((m, length), dtype=torch.int8, device=x2.device)
    scale = torch.empty((m,), dtype=torch.float16, device=x2.device)
    if gsum is None:
        gsum = torch.zeros(
            (touched_groups(k0, length), rows), dtype=torch.int32, device=x2.device
        )
    cols = amax.shape[1] if amax.dim() == 2 else 1
    assert amax.is_contiguous() and amax.numel() == m * cols, (
        "amax is [M] or a contiguous [M, C] buffer"
    )
    ext.act_quant(
        x2,
        k0,
        length,
        amax,
        codes,
        codes_t,
        scale,
        gsum,
        rows,
        _wavefronts_per_row(m, length),
        cols,
    )
    return codes, codes_t, scale, gsum


def quantize(x2: torch.Tensor, k0: int, length: int, mt: int):
    """``int8_act_quant`` of the slice [k0, k0 + length) of each row of ``x2``
    with the row's own amax: ``(codes, codes_t, scale, gsum)`` as in
    ``quantize_with``."""
    ext = _ext()
    assert ext is not None
    m, _ = x2.shape
    rows = 16 * mt
    groups = touched_groups(k0, length)
    codes = torch.empty((m, length), dtype=torch.int8, device=x2.device)
    codes_t = torch.empty((m, length), dtype=torch.int8, device=x2.device)
    scale = torch.empty((m,), dtype=torch.float16, device=x2.device)
    gsum = torch.empty((groups, rows), dtype=torch.int32, device=x2.device)
    if m >= 128 and length <= _FUSED_MAX_COLUMNS:
        ext.act_quant_fused(x2, k0, length, codes, codes_t, scale, gsum, rows)
    else:
        amax, gsum = quantize_amax(x2, k0, length, mt)
        return quantize_with(x2, k0, length, mt, amax, gsum)
    return codes, codes_t, scale, gsum


def gemm_stream(
    codes_t: torch.Tensor,
    scale: torch.Tensor,
    gsum: torch.Tensor,
    weight_packed: torch.Tensor,
    so: torch.Tensor,
    k0: int,
    split: int,
    mt: int,
) -> torch.Tensor:
    """BF16 [M, N]: the weight-streaming GEMM over the shard [k0, k0 + L)."""
    ext = _ext()
    assert ext is not None
    return ext.gemm_stream(codes_t, scale, gsum, weight_packed, so, k0, split, mt)


def tile_split(m: int, n: int, length: int, k0: int) -> int:
    """SPLIT_K for the tile GEMM (128 x 128 tiles): 1 while the tiles fill the
    card by themselves (a prefill batch); for a narrow layer at a small M,
    where the column tiles leave most of the 120 CUs idle (q/k/v at M = 128 is
    18 tiles), the most splits whose tiles still fit one wave, which makes
    every block's chain of stages shortest. Splits are ranges of whole
    256-groups, reduced in Meta's small-M order (FP32 partials times the token
    scale, summed). The count depends on M and the K slice, never on the other
    columns of the GEMM beyond its tile count."""
    if _NO_SPLIT or not _TILE_SPLIT:
        return 1
    tiles = ((n + 127) // 128) * ((m + 127) // 128)
    if tiles * 2 > _TILE_CUS:
        return 1
    groups = touched_groups(k0, length)
    split = 1
    # six at most: a tile's K slice has 26 groups here, and beyond six the
    # second wave of blocks costs more than the shorter chain saves
    for s in (2, 3, 4, 5, 6):
        if tiles * s > _TILE_CUS or s > groups:
            break
        split = s
    return split


def gemm_tile(
    codes: torch.Tensor,
    scale: torch.Tensor,
    weight_packed: torch.Tensor,
    so: torch.Tensor,
    k0: int,
    split: int = 1,
) -> torch.Tensor:
    """BF16 [M, N]: the tile GEMM over the slice [k0, k0 + L); ``split`` > 1
    runs it as that many ranges of whole 256-groups and reduces them in order."""
    ext = _ext()
    assert ext is not None
    return ext.gemm_tile(codes, scale, weight_packed, so, k0, split)


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """BF16 [M, F]: ``silu(gate) * up`` of a BF16 [M, 2F] tensor in Meta's
    eager order (SiLU rounded to BF16 before the product)."""
    ext = _ext()
    assert ext is not None
    return ext.silu_mul(gate_up)
