# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.fractional_q4.config import (
    is_fractional_q4,
)
from vllm.model_executor.layers.residual_int8 import (
    decoder_norm as residual_norm,
)
from vllm.model_executor.layers.residual_int8 import (
    materialize,
)
from vllm.triton_utils import tl, triton
from vllm.utils import step_timeline as _step_timeline
from vllm.utils.torch_utils import direct_register_custom_op

from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import AutoWeightsLoader, maybe_prefix

# VLLM_STEP_TIMELINE=1: marks between the drafter's sections (nothing runs when off)
_TL = _step_timeline.enabled()



@triton.jit
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
    mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    x_row = x_ptr + row * x_stride_row
    accumulator = (
        tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)

    for tap in tl.static_range(1, TAPS):
        tap_mask = mask & (position >= tap)
        coefficient = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_stride_tap + groups,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + (row - tap) * x_stride_row + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += coefficient * x

    tl.store(
        output_ptr + row * output_stride_row + channels,
        accumulator,
        mask=mask,
    )


def dflash2_grouped_conv_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """DFlash2 grouped convolution adapted from LightSeek TokenSpeed PR #1399."""
    return _launch_grouped_conv(x, delta, base, block_size, group_size, True)


def _launch_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    enable_fp_fusion: bool,
) -> torch.Tensor:
    num_rows, num_channels = x.shape
    output = torch.empty_like(x)
    if num_rows == 0:
        return output

    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _dflash2_grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
        num_warps=4,
        enable_fp_fusion=enable_fp_fusion,
    )
    return output


def dflash2_grouped_conv_reference_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """The same convolution without FP fusion.

    Meta's DFlash reference computes each tap as a rounded FP32 product and
    then a rounded FP32 add. A contracted FMA skips the first rounding, so
    a checkpoint served exactly as published takes this variant.
    """
    return _launch_grouped_conv(x, delta, base, block_size, group_size, False)


def dflash2_grouped_conv_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="dflash2_grouped_conv",
    op_func=dflash2_grouped_conv_impl,
    fake_impl=dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)

direct_register_custom_op(
    op_name="dflash2_grouped_conv_reference",
    op_func=dflash2_grouped_conv_reference_impl,
    fake_impl=dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.ops.vllm.dflash2_grouped_conv(x, delta, base, block_size, group_size)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    reference: bool = False,
) -> torch.Tensor:
    if hidden_states.is_cuda:
        if reference:
            return torch.ops.vllm.dflash2_grouped_conv_reference(
                hidden_states, delta, base, block_size, group_size
            )
        return dflash2_grouped_conv(hidden_states, delta, base, block_size, group_size)

    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2)


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        # A fractional_q4 checkpoint keeps this projection and its base
        # kernel in BF16, exactly as published: it takes no quant method.
        self.exact_bf16 = is_fractional_q4(quant_config)
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None if self.exact_bf16 else quant_config,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def process_weights_after_loading(self) -> None:
        """W8A8 (gfx908 int8 doctrine) for the projection.

        The conv coefficients this GEMM produces multiply the residual
        stream; per-channel weight quant at the 1/254 bound perturbs them
        far below the bf16 conv arithmetic's own rounding.
        """
        if self.exact_bf16:
            return
        if os.environ.get("VLLM_GFX908_DF2_W8A8", "1") != "1":
            return

        if not isinstance(self.kernel_projection.quant_method, UnquantizedLinearMethod):
            # Packed checkpoint bytes belong to the projection's quantizer.
            return
        w = self.kernel_projection.weight.data.float()
        wmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        self._kp_s = (wmax / 127.0).to(torch.float32).contiguous()
        self._kp_q = (
            (w / self._kp_s).round_().clamp_(-127, 127).to(torch.int8).contiguous()
        )
        # Conv base planes: int8 W8A8-everywhere. If the checkpoint did not
        # ship int8 planes, quantize the loaded bf16 base per (side, tap)
        # and free it; _convolve dequantizes on add.
        if (
            os.environ.get("VLLM_GFX908_DF2_CONV_I8", "1") == "1"
            and getattr(self, "_bk_q", None) is None
        ):
            wb = self.base_kernel.data.float()
            amax = wb.abs().amax(dim=-1).clamp(min=1e-12)  # [2, taps]
            s = (amax / 127.0).to(torch.float32).contiguous()
            q = (wb / s.unsqueeze(-1)).round().clamp(
                -127, 127).to(torch.int8).contiguous()
            self._bk_q = q
            self._bk_s = s
            self.base_kernel.data.zero_()
            self._dequant_planes()

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        """Consume `base_kernel[.i8|.scale]` (E4); forward the rest unchanged.

        With VLLM_GFX908_DF2_CONV_I8=1 and int8 planes shipped alongside the
        bf16 tensor, stash `_bk_q`/`_bk_s` for dequant-on-add in `_convolve`
        and leave the bf16 `base_kernel` param unloaded (zeroed) so the conv
        never reads a materialized bf16 base weight. Without the flag (or
        without the int8 tensors) the bf16 path is byte-identical to before.
        """
        items = dict(weights)
        loaded: set[str] = set()
        q = items.pop("base_kernel.i8", None)
        scale = items.pop("base_kernel.scale", None)
        if q is not None or scale is not None:
            if os.environ.get("VLLM_GFX908_DF2_CONV_I8", "0") != "1":
                # Flag off: the bf16 base_kernel loaded below is authoritative.
                loaded |= {"base_kernel.i8", "base_kernel.scale"}
            elif q is None or scale is None:
                raise ValueError(
                    "VLLM_GFX908_DF2_CONV_I8=1 needs both 'base_kernel.i8' "
                    "and 'base_kernel.scale' in the checkpoint."
                )
            else:
                shape = self.base_kernel.shape
                if q.shape != shape or scale.shape != shape[:2]:
                    raise ValueError(
                        f"base_kernel.i8 {tuple(q.shape)} / .scale "
                        f"{tuple(scale.shape)} do not match base_kernel "
                        f"{tuple(shape)}."
                    )
                self._bk_q = q.to(torch.int8).contiguous()
                self._bk_s = scale.to(torch.float32).contiguous()
                self.base_kernel.data.zero_()
                self._dequant_planes()
                items.pop("base_kernel", None)
                loaded |= {"base_kernel.i8", "base_kernel.scale"}
        loaded |= AutoWeightsLoader(self).load_weights(items.items())
        return loaded

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Coefficients are a reference-dtype control surface. The activation
        # convolution itself consumes and produces explicit GS128 payloads.
        hidden_states = materialize(hidden_states)
        if hasattr(self, "_kp_q"):
            flat = hidden_states.reshape(-1, hidden_states.shape[-1]).to(
                torch.float16
            )
            x_q, x_s = torch.ops.vllm.rocm_aiter_pertoken_quant_int8(flat)
            out = torch.ops.vllm.rocm_aiter_gemm_a8w8_ck(
                x_q, self._kp_q, x_s, self._kp_s, flat.dtype
            )
            return out.reshape(*hidden_states.shape[:-1], -1).to(
                self.base_kernel.dtype
            )
        return self.kernel_projection(hidden_states)

    def _dequant_planes(self):
        """Dequantize the int8 base planes once (static weights).

        Rebuilding them per call cost three tiny kernels per conv, four
        convs per layer; the values are identical (same codes, same scales).
        """
        planes = getattr(self, "_bk_planes", None)
        if planes is None:
            planes = tuple(
                (self._bk_q[i].to(torch.float32)
                 * self._bk_s[i].unsqueeze(-1)).to(self.base_kernel.dtype)
                for i in range(2)
            )
            self._bk_planes = planes
        return planes

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        base = self.base_kernel[side]
        from vllm.model_executor.layers.residual_int8 import ResidualInt8

        if isinstance(hidden_states, ResidualInt8):
            from vllm.model_executor.layers.decoder_int8 import grouped_conv

            return grouped_conv(hidden_states, delta, base, self.block_size,
                                self.group_size)
        if getattr(self, "_bk_q", None) is not None:
            # E4 dequant-on-add: rebuild this side's plane from per-[side,tap]
            # int8 + fp32 scales instead of reading a bf16 base weight.
            base = self._dequant_planes()[side]
            if base.dtype != delta.dtype:
                base = base.to(delta.dtype)
        if os.environ.get("VLLM_DECODE_INT8_INTERMEDIATES") == "1":
            from vllm.model_executor.layers.decode_int8 import DecodeInt8Tensor

            if isinstance(hidden_states, DecodeInt8Tensor):
                if self.taps != 2:
                    raise ValueError("Decode INT8 supports the deployed two-tap conv")
                return hidden_states._replace(
                    # prepare() selects one side of [M,2,taps,groups],
                    # so the coefficient view has a strided row dimension.
                    conv_delta=delta.contiguous(), conv_base=base.contiguous(),
                    conv_block_size=self.block_size, conv_group_size=self.group_size,
                )
        return _grouped_conv(
            hidden_states,
            delta,
            base,
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
            reference=self.exact_bf16,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self._project(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        self._audit_layer_idx = layer_idx
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            # Query tokens per request: the bonus token plus the mask tokens.
            block_size=1 + speculative_config.num_speculative_tokens,
            # The PTQR GPTQ exports store their conv projections in the
            # draft's float dtype for W8A8 conversion after loading. Other
            # checkpoint formats may supply packed projections or exclusions.
            params_dtype=speculative_config.draft_model_config.dtype,
            quant_config=(
                None
                if quant_config and quant_config.get_name() in ("gptq", "auto_gptq")
                else quant_config
            ),
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _TL:
            _step_timeline.mark("d.l_innorm")
        hidden_states, residual = residual_norm(
            self.input_layernorm, hidden_states, residual
        )

        dbg = os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not (
            torch.cuda.is_current_stream_capturing()
        )

        def _dbg(tag, t):
            if dbg or os.environ.get("VLLM_DFLASH_AUDIT"):
                t = materialize(t)
            if dbg:
                print(
                    f"[SPEC-DBGA] {id(self) % 1000} {tag} "
                    f"nan={int(t.isnan().sum())}/{t.numel()} "
                    f"absmax={float(t.abs().max()):.3f}",
                    flush=True,
                )
                _dump_dir = os.environ.get("VLLM_SPEC_DEBUG_TENSORS")
                if _dump_dir and tag in (
                    "layer_in", "attn_conv_prep", "attn_out", "attn_conv_fin",
                    "mlp_conv_prep", "mlp_out", "mlp_conv_fin",
                ):
                    # one file per (layer, stage, call); training-fidelity work
                    import pathlib as _pl

                    from .qwen3_dflash import spec_round as _sr
                    _pl.Path(_dump_dir).mkdir(parents=True, exist_ok=True)
                    torch.save(
                        t.detach().float().cpu(),
                        f"{_dump_dir}/R{_sr()}_W" + str(torch.cuda.current_device()) + f"_L{self._audit_layer_idx}_{tag}.pt",
                    )
            if os.environ.get("VLLM_DFLASH_AUDIT"):
                from vllm import quant_audit_recorder as _qa

                _qa.record_dflash_stage(
                    f"layer{self._audit_layer_idx}_{tag}", hidden=t
                )

        # Profiling ablations (inert unless VLLM_DFLASH_ABLATE lists them):
        # "attn" / "mlp" skip the sub-layer compute (zero output keeps the
        # shapes), "attn_conv" / "mlp_conv" skip the grouped-conv pair.
        ablate = os.environ.get("VLLM_DFLASH_ABLATE", "")

        _dbg("layer_in", residual if residual is not None else hidden_states)
        if _TL:
            _step_timeline.mark("d.a_conv_prep")
        if "attn_conv" in ablate:
            coefficients = None
        else:
            hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
            _dbg("attn_conv_prep", hidden_states)
        if _TL:
            _step_timeline.mark("d.attn")
        if "attn" in ablate:
            hidden_states = torch.zeros_like(hidden_states)
        else:
            hidden_states = self.self_attn(
                positions=positions, hidden_states=hidden_states
            )
        _dbg("attn_out", hidden_states)
        if _TL:
            _step_timeline.mark("d.a_out")
        if coefficients is not None:
            hidden_states = self.attention_conv.finish(hidden_states, coefficients)
            _dbg("attn_conv_fin", hidden_states)

        if _TL:
            _step_timeline.mark("d.l_norm2")
        hidden_states, residual = residual_norm(
            self.post_attention_layernorm, hidden_states, residual
        )
        if _TL:
            _step_timeline.mark("d.m_conv_prep")
        if "mlp_conv" in ablate:
            coefficients = None
        else:
            hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
            _dbg("mlp_conv_prep", hidden_states)
        if _TL:
            _step_timeline.mark("d.mlp")
        if "mlp" in ablate:
            hidden_states = torch.zeros_like(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        _dbg("mlp_out", hidden_states)
        if _TL:
            _step_timeline.mark("d.m_conv_fin")
        if coefficients is not None:
            hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
            _dbg("mlp_conv_fin", hidden_states)
        return hidden_states, residual


def _codebook_lookup(table, ids: torch.Tensor) -> torch.Tensor:
    """Gather codebook rows, dequantizing int8 tables after the lookup."""
    if isinstance(table, tuple):
        q, s = table
        return (q[ids].float() * s[ids]).to(torch.bfloat16)
    return table[ids]


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
    exact: bool = False,
) -> torch.Tensor:
    successors = _codebook_lookup(successor_table, candidate_ids)
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = _codebook_lookup(predecessor_table, predecessor_ids)
    pair_scores = torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )
    if exact:
        # Meta's DFlash2 reference adds the unary logits to the pair scores
        # in FP32 (``unary_logits.float()[:, :, None] + pair_scores.float()``).
        return unary_logits.float()[:, :, None] + pair_scores.float()
    return unary_logits[:, :, None] + pair_scores


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        # Set by the draft model when the trained selector softcaps its
        # corrected edge scores; None leaves the scores untouched.
        self.post_softcap: float | None = None
        # Set by the draft model for a checkpoint served exactly as published.
        self.exact_bf16 = False
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def process_weights_after_loading(self) -> None:
        """W8A8 for the hidden projection (codebooks stay float — audited).

        The 5120->256 projection runs once per drafted step; the codebooks
        it feeds are candidate-row gathers whose ranking drives acceptance
        and remain bf16 per the audit's explicit exception.
        """
        if self.exact_bf16:
            return
        if os.environ.get("VLLM_GFX908_DF2_W8A8", "1") != "1":
            return
        w = self.hidden_projection.weight.data.float()
        wmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        self._hp_s = (wmax / 127.0).to(torch.float32).contiguous()
        self._hp_q = (
            (w / self._hp_s).round_().clamp_(-127, 127).to(torch.int8).contiguous()
        )
        # Codebooks: int8 tables with one fp16 scale per row. The gather
        # dequantizes only the selected rows; the ranking still sees the
        # quantized values (PTQR trains this grid).
        if os.environ.get("VLLM_GFX908_DF2_CODEBOOK_I8", "1") == "1":
            for tag, name in (("_pc", "predecessor_codebook"),
                              ("_sc", "successor_codebook")):
                wb = getattr(self, name).data.float()
                sc = (wb.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
                      / 127.0).to(torch.float16)
                qc = (wb / sc.float()).round().clamp(-128, 127).to(torch.int8)
                setattr(self, tag + "_q", qc.contiguous())
                setattr(self, tag + "_s", sc.contiguous())

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        if hasattr(self, "_hp_q"):
            flat = hidden_states.reshape(-1, hidden_states.shape[-1]).to(
                torch.float16
            )
            x_q, x_s = torch.ops.vllm.rocm_aiter_pertoken_quant_int8(flat)
            hidden = torch.ops.vllm.rocm_aiter_gemm_a8w8_ck(
                x_q, self._hp_q, x_s, self._hp_s, flat.dtype
            ).reshape(*hidden_states.shape[:-1], -1).to(
                self.predecessor_codebook.dtype
            )
        else:
            hidden = self.hidden_projection(hidden_states)
        pred = (
            (self._pc_q, self._pc_s)
            if getattr(self, "_pc_q", None) is not None
            else self.predecessor_codebook
        )
        succ = (
            (self._sc_q, self._sc_s)
            if getattr(self, "_sc_q", None) is not None
            else self.successor_codebook
        )
        scores = _score_edges(
            pred,
            succ,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )
        cap = self.post_softcap
        return cap * torch.tanh(scores / cap) if cap else scores


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        # Without its own tag the selector shares the draft head's compile cache.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(draft_config["selector_top_k"]),
                params_dtype=vllm_config.speculative_config.draft_model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
            )
        self.candidate_selector.exact_bf16 = is_fractional_q4(self.quant_config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids) * self.input_embedding_scale


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        # A trained selector softcaps either the unary logits before they
        # correct the edge scores, or the corrected scores themselves.
        softcap_mode = draft_config.get("selector_softcap_mode", "before_correction")
        if softcap_mode not in ("before_correction", "after_correction"):
            raise ValueError(
                "selector_softcap_mode must be before_correction or "
                f"after_correction; got {softcap_mode!r}"
            )
        self.model.candidate_selector.post_softcap = (
            softcap if softcap > 0 and softcap_mode == "after_correction" else None
        )
        self.candidate_logits_processor = LogitsProcessor(
            vllm_config.model_config.get_vocab_size(),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=(
                softcap if softcap > 0 and softcap_mode == "before_correction" else None
            ),
        )
        # A fractional_q4 draft selects candidates as Meta's reference does.
        self.reference_arith = getattr(self.model.quant_config, "reference_arith", False)

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The candidate head is the target's lm_head, and the processor takes
        # its head dtype from the target config (the draft VllmConfig keeps the
        # target's model_config). A bf16 draft on an fp16 target must hand the
        # shared quantized head activations in that dtype, as the GPTQ drafts
        # already do through their quantized layers.
        head_dtype = self.candidate_logits_processor.head_dtype
        if head_dtype is not None and hidden_states.dtype != head_dtype:
            hidden_states = hidden_states.to(head_dtype)
        top_k = self.model.candidate_selector.top_k
        if self.reference_arith:
            return self.candidate_logits_processor.get_top_k_tokens_reference_rule(
                self.lm_head, hidden_states, top_k
            )
        return self.candidate_logits_processor.get_top_k_tokens(
            self.lm_head, hidden_states, top_k
        )


EntryClass = DFlash2Qwen3ForCausalLM
