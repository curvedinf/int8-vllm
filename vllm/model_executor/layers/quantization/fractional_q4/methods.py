# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed ``fractional_q4`` layers: uint4 or int8 codes with FP16 group
metadata, BF16 activations.

The weights stay packed exactly as the checkpoint stores them. Each forward
rebuilds the BF16 weight rows in FP32 inside the GEMM kernel, so the matmul
sees the same operands as Meta's eager reference (see ``reference.py``):

* ``FractionalQ4LinearMethod(quantized_act=False)``: W4A16, the DFlash-2
  drafter. Activations are BF16 and untouched.
* ``FractionalQ4LinearMethod(quantized_act=True)``: the QAD target linears and
  lm_head. Activations take the per-token INT8 fake quantization first; the
  GEMM then consumes ``BF16(codes * scale)``.
* ``fmt="affine"`` / ``fmt="int8"``: the vision tower's ``Q4_1`` and ``Q8_0``
  modules, with BF16 activations.

A tensor-parallel row shard can start inside a group (TP4 ``down_proj``: 4992
columns, 19.5 groups of 256). Such a layer loads the whole K and cuts its
slice after loading; the slice carries the groups it touches and the kernel
reads the group of each K tile from the unsharded column. No padding is added
and no scale is replicated.

``VLLM_FRACTIONAL_Q4_EAGER_CHAIN=1`` (tests only) runs every layer through the
plain-torch reference chain instead of the kernels, and
``VLLM_FRACTIONAL_Q4_INFERENCE_ORACLE=1`` through Meta's inference numerics
computed by torch in float64 (``reference.inference_linear``).

On gfx908 the quantized-activation layers go through Meta's inference kernels
(``w4a8.py``: exact INT32 dot per 256-group, FP32 group math) when they are
built: the weight-streaming GEMM for M <= 64 and the tile GEMM for M > 64,
over full rows or a tensor-parallel row shard. As in Meta's own stack, the
linear weights are permuted at load into the kernel layout of
``pack_q4_zpf16_linear`` (a nibble permutation per 256-code block: same
dtype, size, groups and values). ``VLLM_GLMIMMER_W4A8=0`` keeps the fallback
(the fake-quantized BF16 GEMM above) everywhere.
"""

import os

import torch
from torch.nn import Parameter

from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.fractional_q4 import reference as ref
from vllm.model_executor.layers.quantization.fractional_q4 import w4a8
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils import step_timeline as _step_timeline

logger = init_logger(__name__)

# Test-only oracles: the plain-torch reference chain (the eager QAD numerics)
# or Meta's inference numerics computed by torch in float64, instead of the
# kernels.
EAGER_CHAIN = os.environ.get("VLLM_FRACTIONAL_Q4_EAGER_CHAIN", "0") == "1"
INFERENCE_ORACLE = os.environ.get("VLLM_FRACTIONAL_Q4_INFERENCE_ORACLE", "0") == "1"

FORMATS = {
    # name: (checkpoint tensors, group size)
    "fractional": ("weight_packed", "weight_scale", "weight_offset"),
    "affine": ("weight_packed", "weight_scale", "weight_min"),
    "int8": ("weight_packed", "weight_scale"),
}
GROUP_SIZES = {
    "fractional": ref.FRACTIONAL_GROUP_SIZE,
    "affine": ref.VISION_GROUP_SIZE,
    "int8": ref.VISION_GROUP_SIZE,
}


def _kernels():
    try:
        from aiter.ops.triton.gemm.basic import gemm_w4_zpf16
    except ImportError as exc:
        raise RuntimeError(
            "fractional_q4 needs gemm_w4_zpf16 from the int8-aiter checkout; "
            "put it on PYTHONPATH"
        ) from exc
    return gemm_w4_zpf16


def _shard_groups(k_offset: int, k_local: int, group: int) -> tuple[int, int]:
    """Half-open range of unsharded groups a K slice touches."""
    return k_offset // group, (k_offset + k_local + group - 1) // group


def _eager_linear(
    x: torch.Tensor, layer, fmt: str, bias: torch.Tensor | None
) -> torch.Tensor:
    """This rank's weight rows dequantized 128 at a time, then a BF16 GEMM:
    the reference chain as plain torch ops."""
    k0 = layer.fq4_k_offset
    k1 = k0 + layer.fq4_k
    full = k0 == 0 and k1 == layer.fq4_stored_k
    if fmt == "fractional":
        dequant = ref.dequant_rows
        first, second = layer.weight_scale, layer.weight_offset
    elif fmt == "affine":
        dequant = ref.dequant_affine_rows
        first, second = layer.weight_scale, layer.weight_min
    else:
        dequant = lambda c, sc, _: ref.dequant_sym_rows(c, sc)  # noqa: E731
        first, second = layer.weight_scale, None
    if full:
        return ref.tiled_gemm_bf16(x, layer.weight_packed, first, second, dequant, bias)
    # A row shard: dequantize whole rows (the slice starts inside a group),
    # then take this rank's columns, 128 output rows at a time.
    out = []
    for i in range(0, layer.weight_packed.shape[0], 128):
        rows = slice(i, i + 128)
        dense = dequant(
            layer.weight_packed[rows],
            first[rows],
            second[rows] if second is not None else None,
        )
        b = None if bias is None else bias[rows].bfloat16()
        out.append(torch.nn.functional.linear(x, dense[:, k0:k1], b))
    return torch.cat(out, dim=-1)


# gemm_w4_zpf16 tiles measured on gfx908 for the DFlash-2 drafter's linears (TP4
# shards) at the decode batch sizes: M is requests x (draft + 1) tokens, 48 at C12
# and 128 at C32.
# The kernel's shape default picks BLOCK_K 32-64 after its LDS fit; these tiles are
# 1.1-1.7x faster on these shapes (per step: drafter GEMMs 22.4 -> 12.9 ms at C32 and
# 14.4 -> 8.3 ms at C12). The kernel accumulates along K in the same order for every
# tile, so each tile's output is the default's bit for bit (checked on every tile that
# is valid for the shard, every shape, M in 16-256). A tile that does not divide the
# shard length or sit inside a group is not offered (down_proj's shard of 4992 codes
# rules out BLOCK_K 256).
# Per layer: (M bound, (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages) or None for the
# kernel's default), first matching bound wins. At 16 rows and fewer and in prefill
# (M > 128) the kernel's default was the fastest, so those keep it.
_W4A16_TILES: dict[str, tuple[tuple[int, tuple | None], ...]] = {
    "fc": (
        (16, None),
        (64, (64, 64, 64, 4, 2)),
        (128, (64, 128, 128, 8, 3)),
    ),
    "qkv_proj": (
        (16, None),
        (64, (64, 32, 64, 4, 4)),
        (128, (64, 32, 128, 4, 3)),
    ),
    "o_proj": ((64, None), (128, (64, 128, 256, 8, 2))),
    "gate_up_proj": ((16, None), (64, (64, 32, 128, 4, 2)), (128, None)),
    "down_proj": (
        (16, None),
        (64, (64, 64, 128, 4, 2)),
        (128, (64, 128, 128, 8, 2)),
    ),
    "ctx_kv_proj": ((64, None), (128, (64, 32, 256, 4, 4))),
}

# (weight rows, this rank's K slice) -> the layer
_W4A16_SHAPES: dict[tuple[int, int], str] = {
    (6656, 33280): "fc",
    (1536, 6656): "qkv_proj",
    (6656, 1024): "o_proj",
    (9984, 6656): "gate_up_proj",
    (6656, 4992): "down_proj",
    (512, 6656): "ctx_kv_proj",
}

_W4A16_TILE_KEYS = (
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "num_warps",
    "num_stages",
)


def _w4a16_tile(layer, m: int) -> dict | None:
    """The measured gemm_w4_zpf16 tile at m rows, or None for the kernel's own."""
    name = _W4A16_SHAPES.get((layer.weight_packed.shape[0], layer.fq4_k))
    for bound, tile in _W4A16_TILES.get(name, ()):
        if m > bound:
            continue
        if tile is None:
            return None
        config = dict(zip(_W4A16_TILE_KEYS, tile, strict=True))
        config.update(GROUP_SIZE_M=1, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1)
        return config
    return None


def _gemm(x: torch.Tensor, layer, fmt: str, bias: torch.Tensor | None) -> torch.Tensor:
    k = _kernels()
    if fmt == "fractional":
        return k.gemm_w4_zpf16(
            x,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            bias=bias,
            k_offset=layer.fq4_k_offset,
            group_size=GROUP_SIZES[fmt],
            config=_w4a16_tile(layer, x.shape[0]),
        )
    if fmt == "affine":
        return k.gemm_w4_affine(
            x,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_min,
            bias=bias,
            k_offset=layer.fq4_k_offset,
            group_size=GROUP_SIZES[fmt],
        )
    return k.gemm_w8_sym(
        x,
        layer.weight_packed,
        layer.weight_scale,
        bias=bias,
        k_offset=layer.fq4_k_offset,
        group_size=GROUP_SIZES[fmt],
    )


# Tests: the all-gather exchange this one replaced (same maximum, slower).
_AMAX_ALL_GATHER = os.environ.get("VLLM_FRACTIONAL_Q4_AMAX_ALL_GATHER", "0") == "1"

# The row-amax exchange buffer (see ``_full_row_amax``): [rows, tp] FP32, zero
# outside this rank's column. Allocated once at its full capacity: a decode
# graph captures its address.
_AMAX_EXCHANGE_ROWS = 65536
_AMAX_EXCHANGE: dict[tuple[int, str], torch.Tensor] = {}


def _exchange_buffer(device: torch.device) -> torch.Tensor:
    """The row-amax exchange buffer: [_AMAX_EXCHANGE_ROWS, tp] FP32, zero
    outside this rank's column, which only pass 1 of the quantizer and
    ``_full_row_amax`` ever write. Allocated once at full capacity so a decode
    graph captures its address."""
    group = get_tp_group()
    key = (group.world_size, str(device))
    buf = _AMAX_EXCHANGE.get(key)
    if buf is None:
        buf = torch.zeros(
            _AMAX_EXCHANGE_ROWS, group.world_size, dtype=torch.float32, device=device
        )
        _AMAX_EXCHANGE[key] = buf
    return buf


def _shard_quantize(
    x2: torch.Tensor, k0: int, length: int, mt: int, shape: str | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A row shard's codes with its row's whole-row amax: pass 1 on the slice,
    the exchange of the ranks' amaxes, pass 2 with the maximum. With one
    wavefront a row (every M >= 64 batch) the exchange is the all-reduce alone:
    pass 1 publishes its amax into this rank's column of the exchange buffer,
    the all-reduce leaves each rank's slice amax in its column, and pass 2
    takes the row's maximum over them; no copy into the buffer and no
    reduction after it. ``shape`` names the timeline pieces when one is
    recorded."""
    m = x2.shape[0]
    group = get_tp_group()
    if group.world_size > 1 and w4a8._wavefronts_per_row(m, length) == 1:
        if os.environ.get("VLLM_TP_AR_NOOP") == "1":
            amax, gsum = w4a8.quantize_amax(x2, k0, length, mt)  # attribution only
        else:
            view = _exchange_buffer(x2.device)[:m]
            amax, gsum = w4a8.quantize_amax(
                x2, k0, length, mt, publish=(view, group.rank)
            )
            if shape:
                _step_timeline.mark(f"q.amax {shape}")
            amax = tensor_model_parallel_all_reduce(view)
        if shape:
            _step_timeline.mark(f"q.xchg {shape}")
        return w4a8.quantize_with(x2, k0, length, mt, amax, gsum)
    amax, gsum = w4a8.quantize_amax(x2, k0, length, mt)
    if shape:
        _step_timeline.mark(f"q.amax {shape}")
    # every rank's slice amax of the row: pass 2 takes the maximum over them
    amax = _full_row_amax(amax) if _AMAX_ALL_GATHER else _exchange_rows_amax(amax)
    if shape:
        _step_timeline.mark(f"q.xchg {shape}")
    return w4a8.quantize_with(x2, k0, length, mt, amax, gsum)


def _full_row_amax(amax: torch.Tensor) -> torch.Tensor:
    """The whole row's amax from every rank's piece of it (``amax`` is this
    rank's).

    The reference scale is ``max(abs(row)) / 127`` over the whole row, which a
    rank holding a row shard cannot know alone. Each rank's amax reaches the
    others through the custom all-reduce: a ``[rows, tp]`` matrix whose
    ``rank`` column carries this rank's amax and is zero elsewhere sums to
    every rank's amax in every column (one contributor per column, so the sum
    is exact), and the local maximum equals what an all-gather yields. One
    RCCL all-gather costs about 0.2 ms on gfx908 however small its payload,
    against about 20 us for the custom all-reduce, and a decode step issues
    two per layer.
    """
    group = get_tp_group()
    world_size, rank = group.world_size, group.rank
    if world_size == 1:
        return amax
    if os.environ.get("VLLM_TP_AR_NOOP") == "1":
        # attribution only: no exchange (the scale is the slice's, not the row's)
        return amax
    rows = amax.numel()
    assert rows <= _AMAX_EXCHANGE_ROWS, rows
    view = _exchange_buffer(amax.device)[:rows]
    view[:, rank].copy_(amax.reshape(rows))
    if _AMAX_ALL_GATHER:
        # The earlier exchange (tests compare the two): one RCCL all-gather.
        return tensor_model_parallel_all_gather(view[:, :1].contiguous()).amax(-1)
    return tensor_model_parallel_all_reduce(view).amax(-1)


def _exchange_rows_amax(amax: torch.Tensor) -> torch.Tensor:
    """The same exchange as a ``[rows, tp]`` matrix, column c holding rank c's
    slice amax of each row (``amax`` itself at TP 1, or with the exchange off).
    The quantizer's pass 2 takes the row's maximum over the columns itself: the
    value ``_full_row_amax`` gives, without the ``amax(-1)`` launch. A decode
    step is rows enough for two of these a layer."""
    group = get_tp_group()
    world_size, rank = group.world_size, group.rank
    if world_size == 1:
        return amax
    if os.environ.get("VLLM_TP_AR_NOOP") == "1":
        return amax
    rows = amax.numel()
    assert rows <= _AMAX_EXCHANGE_ROWS, rows
    view = _exchange_buffer(amax.device)[:rows]
    view[:, rank].copy_(amax.reshape(rows))
    return tensor_model_parallel_all_reduce(view)


def _kernel_linear(
    x2: torch.Tensor, layer, bias: torch.Tensor | None
) -> torch.Tensor | None:
    """Meta's inference kernels on gfx908 (w4a8.py): the weight-streaming GEMM
    for M <= 64 and the tile GEMM for M > 64, over full rows or a row shard."""
    m, length = x2.shape
    k0 = layer.fq4_k_offset
    # rows per group-sum entry: the streaming kernel's row tile, or M rounded
    # up to 16 for the tile kernel (which forms its own group sums)
    mt = (1 if m <= 16 else 2 if m <= 32 else 4) if m <= 64 else (m + 15) // 16
    # VLLM_STEP_TIMELINE: the quantizer's passes, the amax exchange and the GEMM
    # as separate pieces (a diagnostic; nothing runs when it is off)
    tl = _step_timeline.marks_enabled()
    shape = f"{layer.weight_packed.shape[0]}x{length}"
    if layer.fq4_row_parallel:
        # The reference scale is the full-row amax: pass 1 on this shard, take
        # the maximum over the ranks, then pass 2 with it.
        codes, codes_t, scale, gsum = _shard_quantize(
            x2, k0, length, mt, shape if tl else None
        )
    else:
        codes, codes_t, scale, gsum = w4a8.quantize(x2, k0, length, mt)
    if tl:
        _step_timeline.mark(f"q.quant {shape}")
    if m <= 64:
        # Meta's split count depends on N, so a layer that joined another's
        # columns (_fuse_columns) streams as the two layers it replaced.
        parts = getattr(layer, "fq4_stream_parts", None)
        if parts is None:
            parts = [(layer.weight_packed, layer.fq4_so)]
        ys = [
            w4a8.gemm_stream(
                codes_t,
                scale,
                gsum,
                w,
                so,
                k0,
                w4a8.split_k(so.shape[1], length, k0),
                mt,
            )
            for w, so in parts
        ]
        y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=-1)
    else:
        # A joined layer (fq4_stream_parts) keeps a column's arithmetic free of
        # the other columns of its GEMM: one launch with the split count its
        # parts agree on, else the parts as the separate layers ran.
        parts = getattr(layer, "fq4_stream_parts", None)
        splits = (
            {w4a8.tile_split(m, w.shape[0], length, k0) for w, _ in parts}
            if parts is not None
            else set()
        )
        if parts is not None and len(splits) != 1:
            ys = [
                w4a8.gemm_tile(
                    codes,
                    scale,
                    w,
                    so_p,
                    k0,
                    w4a8.tile_split(m, w.shape[0], length, k0),
                )
                for w, so_p in parts
            ]
            y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=-1)
        else:
            split = (
                splits.pop()
                if splits
                else w4a8.tile_split(m, layer.weight_packed.shape[0], length, k0)
            )
            y = w4a8.gemm_tile(
                codes, scale, layer.weight_packed, layer.fq4_so, k0, split
            )
    if tl:
        _step_timeline.mark(f"q.gemm {shape}")
    if bias is not None:
        y = y + bias
    return y


def _fuse_columns(layer: torch.nn.Module) -> None:
    """``layer.fq4_fuse_with`` names another column-parallel layer on the same
    input (the model sets it). With the kernels serving both, the packed rows
    of ``layer`` follow the other's in one GEMM: one launch over every column
    instead of two. A column's arithmetic does not depend on which other
    columns share its GEMM (both kernels reduce along K per column), so the
    outputs are the separate GEMMs' values. Without the kernels (or with
    weights that were processed before loading) the layers stay separate and
    the model's forward calls both."""
    first = getattr(layer, "fq4_fuse_with", None)
    if first is None:
        return
    layer.fq4_fuse_with = None
    if not (hasattr(layer, "fq4_so") and hasattr(first, "fq4_so")):
        return
    n1 = first.weight_packed.shape[0]
    n2 = layer.weight_packed.shape[0]
    first.weight_packed = Parameter(
        torch.cat([first.weight_packed.data, layer.weight_packed.data]),
        requires_grad=False,
    )
    first.fq4_so = torch.cat([first.fq4_so, layer.fq4_so], dim=1).contiguous()
    first.fq4_fused_rows = (n1, n1 + n2)
    # the tile GEMM (M > 64) takes both; the weight-streaming GEMM takes each
    # part with the split count of its own N
    first.fq4_stream_parts = [
        (first.weight_packed.data[:n1], first.fq4_so[:, :n1].contiguous()),
        (first.weight_packed.data[n1:], first.fq4_so[:, n1:].contiguous()),
    ]
    fmt = getattr(layer, "fq4_format", None) or getattr(
        first, "fq4_format", "fractional"
    )
    for name in ("weight_packed", "fq4_so", *FORMATS[fmt][1:]):
        if hasattr(layer, name):
            delattr(layer, name)


class FractionalQ4LinearMethod(LinearMethodBase):
    """A packed ``fractional_q4`` / ``Q4_1`` / ``Q8_0`` linear layer."""

    def __init__(self, *, quantized_act: bool = False, fmt: str = "fractional"):
        super().__init__()
        if fmt not in FORMATS:
            raise ValueError(f"Unknown fractional_q4 format {fmt!r}")
        self.quantized_act = quantized_act
        self.fmt = fmt
        self.group_size = GROUP_SIZES[fmt]

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight_loader = extra_weight_attrs["weight_loader"]
        output_partition = sum(output_partition_sizes)
        row_parallel = (
            isinstance(layer, RowParallelLinear)
            and getattr(layer, "tp_size", 1) > 1
            and not getattr(layer, "disable_tp", False)
        )
        # A row shard can start inside a group, so a row-parallel layer keeps
        # the whole K while loading and cuts its slice at finalize.
        stored_k = input_size if row_parallel else input_size_per_partition
        group = self.group_size
        if stored_k % group:
            raise ValueError(
                f"fractional_q4: K={stored_k} is not a multiple of the "
                f"{self.fmt} group size {group}"
            )
        layer.params_dtype = params_dtype
        layer.fq4_format = self.fmt
        layer.fq4_row_parallel = row_parallel
        layer.fq4_stored_k = stored_k

        names = FORMATS[self.fmt]
        if self.fmt == "int8":
            weight = Parameter(
                torch.empty(output_partition, stored_k, dtype=torch.int8),
                requires_grad=False,
            )
        else:
            weight = Parameter(
                torch.empty(output_partition, stored_k // 2, dtype=torch.uint8),
                requires_grad=False,
            )
        # Packing is along K (dim 1); every loader narrows the output dim.
        set_weight_attrs(
            weight,
            {
                "output_dim": 0,
                "packed_dim": None if self.fmt == "int8" else 1,
                "packed_factor": 1 if self.fmt == "int8" else 2,
                "weight_loader": weight_loader,
            },
        )
        layer.register_parameter("weight_packed", weight)
        for name in names[1:]:
            meta = Parameter(
                torch.empty(output_partition, stored_k // group, dtype=torch.float16),
                requires_grad=False,
            )
            set_weight_attrs(meta, {"output_dim": 0, "weight_loader": weight_loader})
            layer.register_parameter(name, meta)

    def _kernels_apply(self) -> bool:
        """Meta's gfx908 inference kernels serve the fractional (zpf16, group
        256) linears with quantized activations when they are built."""
        return (
            self.quantized_act
            and self.fmt == "fractional"
            and not EAGER_CHAIN
            and not INFERENCE_ORACLE
            and w4a8.available()
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._process_layer(layer)
        _fuse_columns(layer)

    def _process_layer(self, layer: torch.nn.Module) -> None:
        group = self.group_size
        if not layer.fq4_row_parallel:
            layer.fq4_k_offset = 0
            layer.fq4_k = layer.fq4_stored_k
            if self._kernels_apply():
                layer.fq4_so = w4a8.pack_scales(layer.weight_scale, layer.weight_offset)
                # Full rows: the kernels serve every M, so the kernel layout
                # replaces the canonical weights outright.
                layer.weight_packed = Parameter(
                    w4a8.pack_linear_layout(layer.weight_packed.data),
                    requires_grad=False,
                )
            return
        k_local = layer.input_size_per_partition
        k0 = layer.tp_rank * k_local
        if k0 % 16 or k_local % 16:
            raise ValueError(
                f"fractional_q4: the row shard at column {k0} with {k_local} "
                "columns is not a multiple of 16"
            )
        if EAGER_CHAIN or INFERENCE_ORACLE:
            # The oracles keep the whole rows and slice the columns themselves.
            layer.fq4_k_offset = k0
            layer.fq4_k = k_local
            return
        g0, g1 = _shard_groups(k0, k_local, group)
        c0, c1 = (
            (k0, k0 + k_local) if self.fmt == "int8" else (k0 // 2, (k0 + k_local) // 2)
        )

        def cut(param: Parameter, lo: int, hi: int) -> Parameter:
            return Parameter(param.data[:, lo:hi].contiguous(), requires_grad=False)

        if self._kernels_apply():
            layer.fq4_whole = w4a8.pack_linear_layout(layer.weight_packed.data)
        layer.weight_packed = cut(layer.weight_packed, c0, c1)
        for name in FORMATS[self.fmt][1:]:
            setattr(layer, name, cut(getattr(layer, name), g0, g1))
        layer.fq4_k_offset = k0
        layer.fq4_k = k_local
        if self._kernels_apply():
            layer.fq4_so = w4a8.pack_scales(layer.weight_scale, layer.weight_offset)
            # The kernels read the row shard in Meta's linear kernel layout, as
            # whole 256-code blocks starting at the shard's first block.
            b0, b1 = w4a8.shard_blocks(k0, k_local)
            layer.weight_packed = Parameter(
                layer.fq4_whole[:, b0:b1].contiguous(), requires_grad=False
            )
            del layer.fq4_whole

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(f"fractional_q4 takes BF16 activations; got {x.dtype}")
        x2 = x.reshape(-1, layer.fq4_k)
        if self._kernels_apply():
            y = _kernel_linear(x2, layer, bias)
            if y is not None:
                return y.reshape(*x.shape[:-1], y.shape[-1])
        if self.quantized_act and INFERENCE_ORACLE and self.fmt == "fractional":
            y = ref.inference_linear(
                x2,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                k_offset=layer.fq4_k_offset,
                length=layer.fq4_k,
                group_size=self.group_size,
            )
            if bias is not None:
                y = y + bias
            return y.reshape(*x.shape[:-1], y.shape[-1])
        if self.quantized_act:
            amax = None
            if layer.fq4_row_parallel:
                # The reference scale is the full-row amax over every rank's
                # piece of the row.
                local = x2.float().abs().amax(-1, keepdim=True)
                amax = _full_row_amax(local).unsqueeze(-1)
            x2 = ref.fake_quant_per_token_int8(x2, amax)
        if EAGER_CHAIN:
            y = _eager_linear(x2, layer, self.fmt, bias)
        else:
            y = _gemm(x2, layer, self.fmt, bias)
        return y.reshape(*x.shape[:-1], y.shape[-1])


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Packed vocab-parallel embedding: row gather, then the exact dequant."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight_loader = extra_weight_attrs["weight_loader"]
        rows = sum(output_partition_sizes)
        group = ref.FRACTIONAL_GROUP_SIZE
        packed = Parameter(
            torch.empty(rows, input_size_per_partition // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(packed, {"output_dim": 0, "weight_loader": weight_loader})
        layer.register_parameter("weight_packed", packed)
        for name in ("weight_scale", "weight_offset"):
            meta = Parameter(
                torch.empty(
                    rows, input_size_per_partition // group, dtype=torch.float16
                ),
                requires_grad=False,
            )
            set_weight_attrs(meta, {"output_dim": 0, "weight_loader": weight_loader})
            layer.register_parameter(name, meta)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return ref.packed_embedding(
            input_, layer.weight_packed, layer.weight_scale, layer.weight_offset
        )

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise RuntimeError("fractional_q4: the token embedding is not a linear layer")


class FractionalQ4VisionQKVMethod(LinearMethodBase):
    """The vision attention's fused ``qkv_proj``: ``q`` and ``k`` are ``Q4_1``
    affine int4, ``v`` is ``Q8_0`` int8.

    The module keeps the fused name the checkpoint mapper targets; behind it
    ``q``/``k`` land in the int4 buffers and ``v`` in the int8 ones. The
    vision tower runs data-parallel (TP 1).
    """

    def __init__(self):
        super().__init__()
        self.affine = FractionalQ4LinearMethod(fmt="affine")
        self.sym = FractionalQ4LinearMethod(fmt="int8")

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if getattr(layer, "tp_size", 1) != 1:
            raise NotImplementedError(
                "fractional_q4 vision attention runs data-parallel "
                "(--mm-encoder-tp-mode data)"
            )
        n_q = layer.num_heads * layer.head_size
        n_kv = layer.num_kv_heads * layer.v_head_size
        n_qk = n_q + n_kv
        k = input_size_per_partition
        group = ref.VISION_GROUP_SIZE
        layer.params_dtype = params_dtype
        layer.fq4_n_qk = n_qk

        def meta(rows: int, dtype: torch.dtype, width: int) -> Parameter:
            p = Parameter(torch.empty(rows, width, dtype=dtype), requires_grad=False)
            set_weight_attrs(p, {"output_dim": 0})
            return p

        # weight_scale holds the q/k scales and, after them, the v scales.
        params = {
            "weight_packed": (meta(n_qk, torch.uint8, k // 2), "affine"),
            "weight_min": (meta(n_qk, torch.float16, k // group), "affine"),
            "weight": (meta(n_kv, torch.int8, k), "int8"),
            "weight_scale": (meta(n_qk + n_kv, torch.float16, k // group), "both"),
        }
        for name, (param, role) in params.items():
            param.weight_loader = _make_vision_qkv_loader(role, n_q, n_qk)
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.fq4_k_offset = 0
        layer.fq4_k = layer.input_size_per_partition

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_qk = layer.fq4_n_qk
        shape = x.shape
        x2 = x.reshape(-1, x.shape[-1])
        k = _kernels()
        if bias is None:
            bias_qk = bias_v = None
        else:
            bias_qk, bias_v = bias[:n_qk], bias[n_qk:]
        if EAGER_CHAIN:
            qk = ref.tiled_gemm_bf16(
                x2,
                layer.weight_packed,
                layer.weight_scale[:n_qk],
                layer.weight_min,
                ref.dequant_affine_rows,
                bias_qk,
            )
            v = ref.tiled_gemm_bf16(
                x2,
                layer.weight,
                layer.weight_scale[n_qk:],
                None,
                ref.dequant_sym_rows,
                bias_v,
            )
        else:
            qk = k.gemm_w4_affine(
                x2,
                layer.weight_packed,
                layer.weight_scale[:n_qk],
                layer.weight_min,
                bias=bias_qk,
                group_size=ref.VISION_GROUP_SIZE,
            )
            v = k.gemm_w8_sym(
                x2,
                layer.weight,
                layer.weight_scale[n_qk:],
                bias=bias_v,
                group_size=ref.VISION_GROUP_SIZE,
            )
        y = torch.cat((qk, v), dim=-1)
        return y.reshape(*shape[:-1], y.shape[-1])


def _make_vision_qkv_loader(role: str, n_q: int, n_qk: int):
    """A loader for one fused-``qkv_proj`` parameter.

    The checkpoint mapper sends ``q_proj``, ``k_proj`` and ``v_proj`` tensors
    to the fused name with a shard id. ``q`` fills rows ``[0, n_q)`` and ``k``
    rows ``[n_q, n_qk)`` of the int4 buffers; ``v`` fills the int8 weight from
    row 0 and the scales after the ``q``/``k`` scales, at row ``n_qk``.
    """

    def load(
        param: Parameter,
        loaded_weight: torch.Tensor,
        shard_id: str | None = None,
        *unused,
    ) -> None:
        # The merged-linear loader passes the shard id; older call sites only
        # set it on the tensor.
        shard = shard_id or getattr(loaded_weight, "shard_id", None)
        if shard == "q":
            start = 0
        elif shard == "k":
            start = n_q
        elif shard == "v":
            start = n_qk if role == "both" else 0
        else:
            raise ValueError(
                f"vision qkv_proj received a tensor without a q/k/v shard id: {shard!r}"
            )
        is_v = shard == "v"
        if (role == "affine" and is_v) or (role == "int8" and not is_v):
            raise ValueError(f"shard {shard!r} does not belong to this buffer")
        rows = loaded_weight.shape[0]
        target = param.data[start : start + rows]
        assert target.shape == loaded_weight.shape, (
            f"vision qkv_proj shard {shard!r}: {tuple(loaded_weight.shape)} "
            f"does not fit rows [{start}, {start + rows}) of {tuple(param.shape)}"
        )
        target.copy_(loaded_weight)

    return load
