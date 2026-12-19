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
plain-torch reference chain instead of the kernels.
"""

import os

import torch
from torch.nn import Parameter

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.fractional_q4 import reference as ref
from vllm.model_executor.utils import set_weight_attrs

logger = init_logger(__name__)

# Test-only oracle: the plain-torch reference chain instead of the kernels.
EAGER_CHAIN = os.environ.get("VLLM_FRACTIONAL_Q4_EAGER_CHAIN", "0") == "1"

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


def _dequant_shard(layer, fmt: str) -> torch.Tensor:
    """BF16 rows of this rank's K slice, for the eager-chain oracle."""
    group = GROUP_SIZES[fmt]
    k0 = layer.fq4_k_offset
    k1 = k0 + layer.fq4_k
    if fmt == "fractional":
        rows = ref.dequant_rows(
            layer.weight_packed, layer.weight_scale, layer.weight_offset
        )
    elif fmt == "affine":
        rows = ref.dequant_affine_rows(
            layer.weight_packed, layer.weight_scale, layer.weight_min
        )
    else:
        rows = ref.dequant_sym_rows(layer.weight_packed, layer.weight_scale)
    return rows[:, k0:k1] if k0 or k1 != rows.shape[1] else rows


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

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        group = self.group_size
        if not layer.fq4_row_parallel or EAGER_CHAIN:
            # The oracle dequantizes the whole rows and slices, so it keeps them.
            layer.fq4_k_offset = 0
            layer.fq4_k = layer.fq4_stored_k
            return
        k_local = layer.input_size_per_partition
        k0 = layer.tp_rank * k_local
        if k0 % 16 or k_local % 16:
            raise ValueError(
                f"fractional_q4: the row shard at column {k0} with {k_local} "
                "columns is not a multiple of 16"
            )
        g0, g1 = _shard_groups(k0, k_local, group)
        c0, c1 = (
            (k0, k0 + k_local) if self.fmt == "int8" else (k0 // 2, (k0 + k_local) // 2)
        )

        def cut(param: Parameter, lo: int, hi: int) -> Parameter:
            return Parameter(param.data[:, lo:hi].contiguous(), requires_grad=False)

        layer.weight_packed = cut(layer.weight_packed, c0, c1)
        for name in FORMATS[self.fmt][1:]:
            setattr(layer, name, cut(getattr(layer, name), g0, g1))
        layer.fq4_k_offset = k0
        layer.fq4_k = k_local

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(f"fractional_q4 takes BF16 activations; got {x.dtype}")
        x2 = x.reshape(-1, layer.fq4_k)
        if self.quantized_act:
            amax = None
            if layer.fq4_row_parallel:
                # The reference scale is the full-row amax: gather every
                # rank's piece before quantizing this shard.
                local = x2.float().abs().amax(-1, keepdim=True)
                amax = tensor_model_parallel_all_gather(local).amax(-1, keepdim=True)
            x2 = ref.fake_quant_per_token_int8(x2, amax)
        if EAGER_CHAIN:
            y = torch.nn.functional.linear(x2, _dequant_shard(layer, self.fmt), bias)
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
                "fractional_q4 vision attention runs data-parallel (--mm-encoder-tp-mode data)"
            )
        weight_loader = extra_weight_attrs["weight_loader"]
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
            qk = torch.nn.functional.linear(
                x2,
                ref.dequant_affine_rows(
                    layer.weight_packed, layer.weight_scale[:n_qk], layer.weight_min
                ),
                bias_qk,
            )
            v = torch.nn.functional.linear(
                x2,
                ref.dequant_sym_rows(layer.weight, layer.weight_scale[n_qk:]),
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

    def load(param: Parameter, loaded_weight: torch.Tensor) -> None:
        shard = getattr(loaded_weight, "shard_id", None)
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
