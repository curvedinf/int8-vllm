# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Flint model (BF16 safetensors or NVFP4 GGUF checkpoints).

Flint is a Qwen3-MoE-style decoder with learned attention sinks, hybrid
sliding-window/full attention (full layers use no RoPE), dense SwiGLU MLPs on
``mlp_only_layers``, sigmoid top-k routing with renormalized weights, and an
ungated shared expert.
"""

import os
from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import (
    CacheConfig,
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    unified_attention_with_output,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .configs import FlintConfig
from .gguf_nvfp4 import find_gguf_file, gguf_nvfp4_weights_iterator
from .ops import linear as flint_linear
from .ops.moe import (
    BF16_DECODE_MAX_TOKENS,
    LL_MOE_MAX_TOKENS,
    FlintBf16DecodeMoE,
    FlintNvfp4Experts,
    LLMoEWeights,
    flint_moe_ll,
    ll_weights_from_layers,
)

# ROCm (gfx908 int8 fork): Flint's own Triton norm kernel fails to
# compile here ("couldn't allocate output register for constraint 'f'" —
# inline-asm rsqrt written for newer gfx targets; kills the worker at the
# first profiling forward). Route norms/activation to the standard fork
# layers, battle-tested on gfx908 by the qwen38 recipe.
if current_platform.is_rocm():
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm

    _silu_and_mul_op = None

    def silu_and_mul(x):
        # CustomOp instances must be created inside model init/forward
        # (config context) — never at module import
        global _silu_and_mul_op
        if _silu_and_mul_op is None:
            _silu_and_mul_op = SiluAndMul()
        return _silu_and_mul_op(x)
else:
    from .ops.norm import RMSNorm, silu_and_mul
from .ops.qk_norm_rope import qk_norm_rope_cache
from .ops.qkv_fused import MAX_M as LL_MAX_TOKENS
from .ops.qkv_fused import flint_qkv_fused

logger = init_logger(__name__)


def _flint_kernels(
    quant_config: QuantizationConfig | None, parallel: ParallelConfig | None = None
) -> bool:
    """Flint's kernels serve the BF16 and NVFP4 checkpoints on a single SM100
    GPU (TP=1, and for the MoE no EP/EPLB); other configurations use vLLM's
    stock layers."""
    if not current_platform.is_device_capability_family(100):
        return False
    if get_tensor_model_parallel_world_size() != 1 or not (
        quant_config is None or isinstance(quant_config, ModelOptNvFp4Config)
    ):
        return False
    return parallel is None or not (
        parallel.enable_expert_parallel or parallel.enable_eplb
    )


# Dequantized to BF16 (without the global scale, so exactly) at load so logits
# can be accumulated in fp32; the global scale is applied to the fp32 logits.
_GGUF_DEQUANTIZED = frozenset({"lm_head"})


def _nvfp4_gguf_quant_config() -> QuantizationConfig:
    # The GGUF reference runtime keeps activations in 16 bits (W4A16).
    return ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        exclude_modules=["model.embed_tokens", "*.mlp.gate", *_GGUF_DEQUANTIZED],
        group_size=16,
    )


class FlintMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        # int8-only dense/shared MLP: resident blockscale weights feed the
        # fused gate_up+SwiGLU+GS128 kernel, and the row-parallel down emits
        # a GS128 payload (its TP partial is reduced by the caller).
        from vllm.model_executor.layers.quantization.auto_gptq import (
            AutoGPTQConfig,
        )

        if isinstance(quant_config, AutoGPTQConfig):
            self.gate_up_proj._gfx908_gated_out = True
            self.down_proj._gfx908_int8_out = True
            self.down_proj._gfx908_payload_out = True
            self.down_proj.skip_reduce = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = flint_linear.gate_up_silu_mul(self.gate_up_proj, x)
        if act is None and (
            getattr(self.gate_up_proj, "_gfx908_w_q", None) is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from vllm.model_executor.layers.decoder_int8 import (
                gate_up_silu_quant,
            )

            act = gate_up_silu_quant(self.gate_up_proj, x)
        if act is None:
            gate_up, _ = self.gate_up_proj(x)
            if (
                os.environ.get("VLLM_GFX908_SILU_QUANT", "1") == "1"
                and gate_up.dtype == torch.bfloat16
                and gate_up.is_cuda
            ):
                # Fused SiLU*up + per-group int8 quant: the down_proj's
                # blockscale path consumes the stash instead of
                # re-quantizing the bf16 activation.
                from vllm.model_executor.layers.quantization.gptq_moe_a8w8 import (
                    silu_mul_quant_rn,
                )
                from vllm.model_executor.layers.rms_norm_int8_quant import (
                    PREQUANT_ATTR,
                )

                gate, up = gate_up.chunk(2, dim=-1)
                act = torch.empty_like(gate)
                q, s = silu_mul_quant_rn(gate, up, out=act)
                setattr(act, PREQUANT_ATTR, (q, s))
            else:
                act = silu_and_mul(gate_up)
        out = self.down_proj(act)
        from vllm.model_executor.layers.residual_int8 import ResidualInt8

        if isinstance(out, ResidualInt8):
            return out
        x, _ = out
        return x


class FlintSparseMoeBlock(nn.Module):
    def __init__(
        self,
        config: FlintConfig,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        # The tensor path adds shared and routed outputs after each TP sum.
        # The GPTQ combine epilogue below consumes rank-local payloads.
        self.shared_expert = FlintMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_expert",
        )
        vllm_config = get_current_vllm_config()
        # NVFP4: Flint's MoE for all batch sizes. BF16: Flint's decode kernels
        # for small batches on the TRTLLM-layout experts, TRTLLM MoE otherwise.
        is_nvfp4 = isinstance(quant_config, ModelOptNvFp4Config)
        use_flint = _flint_kernels(quant_config, vllm_config.parallel_config)
        if use_flint:
            assert config.router_score_function == "sigmoid"
            assert config.norm_topk_prob
        self.use_flint_kernel = use_flint and is_nvfp4
        self.bf16_decode: FlintBf16DecodeMoE | None = None
        self._ll_weights: LLMoEWeights | None = None
        if self.use_flint_kernel:
            self.experts = FlintNvfp4Experts(
                config.num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts_per_tok,
                vllm_config.scheduler_config.max_num_batched_tokens,
            )
            return
        self.experts = FusedMoEFactory(
            shared_experts=None,
            gate=self.gate,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            scoring_func=config.router_score_function,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )
        if use_flint:
            self.bf16_decode = FlintBf16DecodeMoE(
                config.num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts_per_tok,
            )
        # Shared expert joins the int8 payload chain: its row-parallel down
        # emits codes/scales (blockscale quant-out epilogue), is folded into
        # the routed combine epilogue (one quant kernel for the whole block)
        # and the combined payload is TP-reduced in the int8 domain. The
        # runner must therefore skip its own float all-reduce.
        from vllm.model_executor.layers.quantization.gptq_moe_a8w8 import (
            A8W8BlockscaleMoEMethod,
        )

        _routed = getattr(self.experts, "routed_experts", None)
        shared_payload = isinstance(
            getattr(_routed, "quant_method", None), A8W8BlockscaleMoEMethod
        )
        shared_down = self.shared_expert.down_proj
        shared_down._gfx908_int8_out = shared_payload
        shared_down._gfx908_payload_out = shared_payload
        shared_down.skip_reduce = shared_payload
        if shared_payload:
            self.experts.moe_config.skip_final_all_reduce = True
            # NOTE: the fused AR+RMSNorm bf16-partials epilogue
            # (VLLM_GFX908_FUSED_EPILOGUE=1) is wired on the decoder layer,
            # not here: it needs self_attn.o_proj, and it is unreachable while
            # the int8 payload boundary (VLLM_GFX908_O_PROJ_I8=1) is on.

    def forward_ll(
        self, attn_out: torch.Tensor, residual: torch.Tensor, norm: RMSNorm
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(mlp(norm(attn_out + residual)), attn_out + residual)`` via the
        fused decode MoE block (NVFP4, M <= LL_MOE_MAX_TOKENS), else None."""
        if not self.use_flint_kernel or attn_out.shape[0] > LL_MOE_MAX_TOKENS:
            return None
        if self._ll_weights is None:
            assert self.experts.weights is not None
            self._ll_weights = ll_weights_from_layers(
                self.gate.weight,
                self.shared_expert.gate_up_proj,
                self.shared_expert.down_proj,
                self.experts.weights,
            )
        return flint_moe_ll(
            attn_out,
            residual,
            norm.weight,
            norm.variance_epsilon,
            self._ll_weights,
            self.top_k,
            self.experts.route_counter,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_flint_kernel:
            return self.experts(hidden_states, self.gate.weight, self.shared_expert)
        if (
            self.bf16_decode is not None
            and hidden_states.shape[0] <= BF16_DECODE_MAX_TOKENS
        ):
            return self.bf16_decode(
                hidden_states,
                self.gate.weight,
                self.experts.routed_experts,
                self.shared_expert,
            )
        from vllm.model_executor.layers.residual_int8 import ResidualInt8

        # The GPTQ down epilogue joins the shared stream before consuming its
        # payload. Tensor outputs issue a TP collective in each branch, so
        # keep both collectives and their subsequent add on the caller's stream.
        if (
            self.shared_expert.down_proj._gfx908_payload_out
            and hidden_states.is_cuda
            and os.environ.get("VLLM_GFX908_SHARED_OVERLAP", "1") == "1"
        ):
            st = getattr(self, "_shared_stream", None)
            if st is None:
                st = self._shared_stream = torch.cuda.Stream(
                    device=hidden_states.device)
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                shared = self.shared_expert(hidden_states)
            _tgt = getattr(self.experts, "routed_experts", self.experts)
            _tgt._shared_stream = st
        else:
            shared = self.shared_expert(hidden_states)
        if not isinstance(shared, ResidualInt8):
            # Non-int8 shared path (other quant backends): keep the branch
            # explicitly instead of dropping it now that the runner no
            # longer owns the shared expert.
            target = getattr(self.experts, "routed_experts", self.experts)
            out = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states)
            if isinstance(out, torch.Tensor) and out.dtype == torch.int8:
                q, s = target._out_quant
                target._out_quant = None
                return ResidualInt8(q, s, torch.bfloat16)
            return out + shared
        target = getattr(self.experts, "routed_experts", self.experts)
        target._shared_out = shared
        out = self.experts(hidden_states=hidden_states, router_logits=hidden_states)
        if isinstance(out, torch.Tensor) and out.dtype == torch.int8:
            q, s = target._out_quant
            target._out_quant = None
            return ResidualInt8(q, s, torch.bfloat16)
        return out


_OP_DBG = [0]


def _op_dbg_count() -> int:
    _OP_DBG[0] += 1
    return _OP_DBG[0]


class FlintAttention(nn.Module):
    def __init__(
        self,
        config: FlintConfig,
        layer_idx: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.head_dim = config.head_dim
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        if _gfx908_payload_lever("VLLM_GFX908_O_PROJ_I8"):
            # INT8 payload boundary: the rows-parallel o_proj (blockscale
            # path) emits codes+scales; the GS128 collective reduces them
            # and the residual/norm seam consumes the payload directly.
            self.o_proj._gfx908_int8_out = True
            self.o_proj.skip_reduce = True
            # Keep this layer on the blockscale path at load: its quant-out
            # epilogue is the only way to emit an int8 payload (the CK path
            # writes bf16).
            self.o_proj._gfx908_payload_out = True
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = None
        if layer_idx not in config.no_rope_layer_indices:
            # Only its cos|sin table is used, by the fused kernels. Kept in
            # fp32 like the reference implementation; get_rope memoizes, so
            # all layers share one table.
            # Flint is released with 512k support (announcement) although the
            # checkpoint's documented configuration is 262,144; the rope table
            # must cover every absolute position or the kernel reads past it.
            # Only the 513-token sliding layers rotate, so positions beyond
            # the trained range stay local.
            max_position = config.max_position_embeddings
            _cfg = get_current_vllm_config_or_none()
            if _cfg is not None and _cfg.model_config is not None:
                max_position = max(
                    max_position, _cfg.model_config.max_model_len)
            self.rotary_emb = get_rope(
                self.head_dim,
                max_position=max_position,
                rope_parameters=config.rope_parameters,
                dtype=torch.float32,
            )
            assert self.rotary_emb.is_neox_style
            assert self.rotary_emb.rotary_dim == self.head_dim
        is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.softmax_offset = make_attention_sink(self.num_heads, torch.float32)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=(
                None if os.environ.get("VLLM_FLINT_NOWIN")
                else (config.sliding_window if is_sliding else None)),
            prefix=f"{prefix}.attn",
            sinks=(None if os.environ.get("VLLM_FLINT_NOSINK")
                   else self.softmax_offset),
        )
        # ROCm (gfx908 int8 fork): no FlashInfer. The attention backend
        # computes sinks and per-layer sliding windows, the separate
        # unified_kv_cache_update op writes the (int8_block_g{G} quantized)
        # cache, and the fused qk-norm/rope/cache-write and Flint decode
        # kernels stay off so the eager fallback below runs.
        self._flashinfer_path = False
        if not current_platform.is_rocm():
            # The fused kernel writes the KV cache itself (in the FlashInfer
            # layout) and then calls the attention backend directly. Imported
            # here so the module imports on platforms without FlashInfer.
            from vllm.v1.attention.backends.flashinfer import (
                FlashInferImpl,
                FlashInferMetadata,
                FlashInferTrtllmAPIDecode,
            )

            impl = self.attn.impl
            assert isinstance(
                impl, FlashInferImpl
            ), "Flint requires FlashInfer attention"
            self._metadata_cls = FlashInferMetadata
            self._decode_cls = FlashInferTrtllmAPIDecode
            assert get_current_vllm_config().model_config.dtype == torch.bfloat16
            assert self.attn.kv_cache_dtype in ("auto", "bfloat16")
            assert impl.kv_sharing_target_layer_name is None
            self.impl = impl
            self._flashinfer_path = True
        else:
            dtype = get_current_vllm_config().model_config.dtype
            if dtype != torch.bfloat16:
                # The HY4 W4A8 kernels run fp16 activations; the GPTQ and
                # NVFP4 paths are bf16.
                assert dtype == torch.float16 and quant_config is not None and (
                    quant_config.get_name() == "hy4_neuqi"
                ), f"Flint requires bf16 activations, got {dtype}"
        # Flint decode attention and the fused low-latency decode path.
        self.flint_decode = _flint_kernels(quant_config) and self._flashinfer_path
        # Largest pure-decode batch served by the Flint kernel; beyond it
        # FlashInfer is faster on the full-attention layers at long context.
        self.max_decode_batch = 64 if is_sliding else 8
        if self.flint_decode:
            assert not config.attention_bias
            from .ops.decode_attention import flint_decode_attention

            self._decode_attention = flint_decode_attention

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if not self._flashinfer_path:
            # ROCm path: no fused writer. Apply the per-head QK RMSNorm and
            # RoPE eagerly (the no-RoPE full-attention layers skip rotary),
            # then hand q/k/v to the attention backend — the AITER unified
            # backend writes the (int8-quantized) KV cache itself.
            num_tokens = qkv.shape[0]
            if os.environ.get("VLLM_GFX908_QK_FUSION", "1") == "1":
                # One fused per-head RMSNorm+RoPE pass (qk_norm_rope_rocm)
                # replaces the eager split/norm/rope chain: 438 -> 58 us
                # per layer at both decode and prefill token counts.
                from vllm.models.flint.ops.qk_norm_rope import (
                    qk_norm_rope_rocm,
                )

                q2, k2 = qk_norm_rope_rocm(
                    qkv, positions,
                    None if self.rotary_emb is None
                    else self.rotary_emb.cos_sin_cache,
                    self.q_norm.weight, self.k_norm.weight,
                    self.num_heads, self.num_kv_heads, self.head_dim,
                    self.q_norm.variance_epsilon,
                    self.rotary_emb is not None)
                q = q2.view(num_tokens, self.num_heads, self.head_dim)
                k = k2.view(num_tokens, self.num_kv_heads, self.head_dim)
                v = qkv[:, self.q_size + self.kv_size:]
            else:
                q, k, v = qkv.split(
                    [self.q_size, self.kv_size, self.kv_size], dim=-1)
                q = self.q_norm(
                    q.view(num_tokens, self.num_heads, self.head_dim))
                k = self.k_norm(
                    k.view(num_tokens, self.num_kv_heads, self.head_dim))
            if self.rotary_emb is not None and (
                    os.environ.get("VLLM_GFX908_QK_FUSION", "1") != "1"):
                # reference numerics (qk_norm_rope.py): rotate in fp32
                # from the fp32 cos/sin cache — vLLM's rotary op rounds
                # the cache to bf16 first, a documented deviation
                cache = self.rotary_emb.cos_sin_cache
                half = self.head_dim // 2
                cpos = positions.long()
                cos = cache[cpos][:, None, :half].to(torch.float32)
                sin = cache[cpos][:, None, half:].to(torch.float32)

                def _rot_fp32(x):
                    xf = x.float()
                    x1, x2 = xf[..., :half], xf[..., half:]
                    return torch.cat([x1 * cos - x2 * sin,
                                      x2 * cos + x1 * sin], -1).to(x.dtype)

                q = _rot_fp32(q)
                k = _rot_fp32(k)
            attn_output = torch.empty_like(q)
            if os.environ.get("VLLM_FLINT_SDPA") and num_tokens <= 4096:
                # DEBUG ONLY (UA isolation): plain flash-style attention,
                # no KV-cache write. Windows + sinks applied explicitly.
                qh = self.num_heads // self.num_kv_heads
                kk = k.view(num_tokens, self.num_kv_heads, self.head_dim) \
                    .repeat_interleave(qh, dim=1)
                vv = v.view(num_tokens, self.num_kv_heads, self.head_dim) \
                    .repeat_interleave(qh, dim=1)
                qq = q.view(num_tokens, self.num_heads, self.head_dim)
                win = getattr(self.attn, "per_layer_sliding_window", None) \
                    or getattr(self.attn, "sliding_window", None)
                scores = torch.einsum("thd,shd->hts", qq.float(),
                                      kk.float()) * (self.head_dim ** -0.5)
                t_idx = torch.arange(num_tokens, device=qq.device)
                mask = t_idx[None, :] > t_idx[:, None]
                if win and win > 0:
                    mask = mask | ((t_idx[:, None] - t_idx[None, :]) >= win)
                sink = getattr(self, "softmax_offset", None)
                if sink is not None:
                    sv = torch.where(
                        torch.isfinite(sink.float()), sink.float(),
                        torch.full_like(sink.float(), float("-inf")))
                    sv = sv.view(1, -1, 1).expand(num_tokens, -1, 1)
                    sc_full = torch.cat([scores.permute(1, 0, 2), sv],
                                        dim=-1)
                else:
                    sc_full = torch.cat(
                        [scores.permute(1, 0, 2),
                         torch.full((num_tokens, self.num_heads, 1),
                                    float("-inf"), device=scores.device)],
                        dim=-1)
                m = mask[None].expand(self.num_heads, -1, -1)
                m = torch.cat([m, torch.zeros(
                    self.num_heads, num_tokens, 1, dtype=torch.bool,
                    device=scores.device)], dim=-1)
                attn = torch.softmax(
                    sc_full.permute(1, 0, 2).masked_fill(m, float("-inf")),
                    -1)
                attn = torch.nan_to_num(attn)[..., :num_tokens]
                out = torch.einsum("hts,shd->thd", attn,
                                   vv.float()).to(q.dtype)
                attn_output.view(num_tokens, self.num_heads,
                                 self.head_dim).copy_(out)
            else:
                # vLLM backends declare forward_includes_kv_cache_update
                # False (UA, Triton, ROCm alike): the cache write is the
                # separate unified_kv_cache_update op that Attention.forward
                # calls before attention. Skipping it left an all-zero
                # cache and zero attention output (matched-window NLL 25.98;
                # a zero-attention teacher ablation gives 26.44).
                kv_dep = None
                if not self.attn.attn_backend.forward_includes_kv_cache_update:
                    kv_dep = unified_kv_cache_update(
                        k.view(num_tokens, self.num_kv_heads, self.head_dim),
                        v.view(num_tokens, self.num_kv_heads, self.head_dim),
                        self.attn.layer_name,
                    )
                unified_attention_with_output(
                    q.view(num_tokens, self.num_heads, self.head_dim),
                    k.view(num_tokens, self.num_kv_heads, self.head_dim),
                    v.view(num_tokens, self.num_kv_heads, self.head_dim),
                    attn_output.view(num_tokens, self.num_heads,
                                     self.head_dim),
                    self.attn.layer_name,
                    kv_cache_dummy_dep=kv_dep,
                )
            if os.environ.get("VLLM_FLINT_DBG_OUT") and not getattr(
                    self, "_dbg_out_done", False):
                self._dbg_out_done = True
                try:
                    from vllm.forward_context import get_forward_context
                    _am = type(get_forward_context().attn_metadata).__name__
                except Exception as _e:  # noqa: BLE001 - debug only
                    _am = f"ERR {_e}"
                print(
                    f"[dbgout {self.attn.layer_name}] "
                    f"impl={type(self.attn.impl).__name__} meta={_am} "
                    f"out_absmax={float(attn_output.abs().max())} "
                    f"q_absmax={float(q.abs().max())}", flush=True)
            o_in = attn_output.view(
                num_tokens, self.num_heads * self.head_dim)
            _payload_ok = (
                _gfx908_payload_lever("VLLM_GFX908_O_PROJ_I8")
                and getattr(self.o_proj, "_ck_q", None) is None
            )
            self.o_proj._gfx908_int8_out = _payload_ok
            self.o_proj.skip_reduce = _payload_ok
            if (
                os.environ.get("VLLM_GFX908_O_PROJ_I8_DBG") == "1"
                and getattr(self.o_proj, "_gfx908_int8_out", False)
                and not torch.cuda.is_current_stream_capturing()
                and _op_dbg_count() < 6
            ):
                # Compare the payload chain against the plain bf16 chain on
                # the exact same activation.
                from vllm.distributed.device_communicators import (
                    residual_g128_all_reduce as _rgd,
                )
                from vllm.model_executor.layers.residual_int8 import (
                    materialize,
                )

                self.o_proj._gfx908_int8_out = False
                self.o_proj.skip_reduce = False
                ref, _ = self.o_proj(o_in)
                self.o_proj._gfx908_int8_out = True
                self.o_proj.skip_reduce = True
                pl, _ = self.o_proj(o_in)
                print(f"[op-dbg] prefix={getattr(self.o_proj,'prefix','?')} "
                      f"pflag={getattr(self.o_proj,'_gfx908_payload_out',None)} "
                      f"m={num_tokens} pl_type={type(pl).__name__} "
                      f"has_codes={hasattr(pl, 'codes')} "
                      f"pl_shape={getattr(pl, 'shape', None)} "
                      f"ck={getattr(self.o_proj, '_ck_q', None) is not None} "
                      f"flags={getattr(self.o_proj, '_gfx908_int8_out', None)},"
                      f"{getattr(self.o_proj, 'skip_reduce', None)}",
                      flush=True)
                if not hasattr(pl, "codes"):
                    return pl
                red = _rgd.all_reduce(pl)
                diff = (materialize(red).float() - ref.float()).abs()
                print(f"[op-dbg] m={num_tokens} "
                      f"max|payload-ref|={diff.max().item():.4g} "
                      f"rel={(diff.norm() / ref.float().norm()).item():.4g} "
                      f"refmax={ref.abs().max().item():.3g} "
                      f"redmax={materialize(red).abs().max().item():.3g}",
                      flush=True)
                return pl
            output, _ = self.o_proj(o_in)
            return output
        k_cache, v_cache, layer_slots = self._cache_views()
        plan = self._decode_plan() if self.flint_decode else None
        q = qk_norm_rope_cache(
            qkv,
            positions,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
            self._cos_sin(),
            k_cache,
            v_cache,
            layer_slots,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            # Flint decode attention waits on the grid dependency before
            # reading q / K / V, so it may start its prologue early.
            launch_dependents=plan is not None,
        )
        num_tokens = qkv.shape[0]
        attn_output = torch.empty_like(q)
        if plan is not None:
            self._run_decode_attention(q, attn_output, *plan)
        else:
            _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            unified_attention_with_output(
                q.view(num_tokens, self.num_heads, self.head_dim),
                k.view(num_tokens, self.num_kv_heads, self.head_dim),
                v.view(num_tokens, self.num_kv_heads, self.head_dim),
                attn_output.view(num_tokens, self.num_heads, self.head_dim),
                self.attn.layer_name,
            )
        output, _ = self.o_proj(attn_output)
        return output

    def _cos_sin(self) -> torch.Tensor | None:
        return None if self.rotary_emb is None else self.rotary_emb.cos_sin_cache

    def _cache_views(
        self,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """(k_cache, v_cache, slot_mapping) for the fused cache write, with the
        caches as [blocks, block_size, kv_heads, head_dim] views; all None while
        the KV cache is unallocated (memory profiling)."""
        kv_cache = self.attn.kv_cache
        if kv_cache.numel() == 0:
            return None, None, None
        # As in FlashInferImpl.do_kv_cache_update: (B, H, N, 2D) -> (B, N, H, D)
        k_cache, v_cache = kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        slot_mapping = get_forward_context().slot_mapping
        assert isinstance(slot_mapping, dict)
        return k_cache, v_cache, slot_mapping.get(self.attn.layer_name)

    def _decode_plan(self) -> tuple | None:
        """(decode metadata, num_decodes, window) when the batch is pure
        single-token decode of at most ``max_decode_batch`` requests (the Flint
        decode attention kernel), else None. K/V are already in the cache."""
        forward_metadata = get_forward_context().attn_metadata
        attn_metadata = (
            forward_metadata.get(self.attn.layer_name)
            if isinstance(forward_metadata, dict)
            else forward_metadata
        )
        if (
            not isinstance(attn_metadata, self._metadata_cls)  # profiling run
            or attn_metadata.num_prefills != 0
            or not 0 < attn_metadata.num_decodes <= self.max_decode_batch
            or attn_metadata.num_decode_tokens != attn_metadata.num_decodes
        ):
            return None
        decode = attn_metadata.decode
        assert isinstance(decode, self._decode_cls)
        assert decode.q_len_per_req == 1 and decode.dcp_query_start_loc is None
        left = self.impl.window_left
        window = left + 1 if left >= 0 else None
        return decode, attn_metadata.num_decodes, window

    def _run_decode_attention(
        self, q: torch.Tensor, out: torch.Tensor, decode, n: int, window: int | None
    ) -> None:
        shape = (-1, self.num_heads, self.head_dim)
        self._decode_attention(
            q.view(shape)[:n],
            self.attn.kv_cache,
            decode.block_tables,
            decode.seq_lens,
            self.impl.sinks,
            window,
            self.impl.scale,
            out.view(shape)[:n],
        )

    def forward_ll(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        input_layernorm: RMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Small pure-decode batches: two fused kernels for the residual-add
        RMSNorm, qkv GEMV, q/k norm, RoPE and KV-cache write, then the Flint
        decode attention. Returns None to fall back to the regular path."""
        if hidden_states.shape[0] > LL_MAX_TOKENS:
            return None
        k_cache, v_cache, layer_slots = self._cache_views()
        plan = self._decode_plan()
        if layer_slots is None or plan is None:
            return None
        layer = self.qkv_proj
        bf16w = layer.weight.dtype == torch.bfloat16
        q, residual = flint_qkv_fused(
            hidden_states,
            residual,
            input_layernorm.weight,
            input_layernorm.variance_epsilon,
            layer.weight,
            None if bf16w else layer.flint_weight_scale,
            None if bf16w else layer.weight_global_scale,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
            self._cos_sin(),
            positions,
            k_cache,
            v_cache,
            layer_slots,
            self.num_heads,
            self.num_kv_heads,
        )
        attn_output = torch.empty_like(q)
        self._run_decode_attention(q, attn_output, *plan)
        output, _ = self.o_proj(attn_output)
        return output, residual


def _gfx908_payload_lever(name: str) -> bool:
    """The GPTQ-only int8 payload seams (o_proj payload boundary, int8
    residual stream) default on for the GPTQ checkpoint; other quant methods
    such as the HY4 W4A8 kernels opt in explicitly."""
    config = get_current_vllm_config_or_none()
    quant = config.quant_config if config is not None else None
    default = (
        "1" if quant is not None and quant.get_name() in ("auto_gptq", "gptq") else "0"
    )
    return os.environ.get(name, default) == "1"


def _stream_i8() -> bool:
    return _gfx908_payload_lever("VLLM_GFX908_STREAM_I8")


def _to_payload(t: torch.Tensor):
    """Layer-output activation -> int8 GS128 payload (stream granularity)."""
    from vllm.model_executor.layers.quantization.gptq_moe_a8w8 import (
        group_quant_rn,
    )
    from vllm.model_executor.layers.residual_int8 import ResidualInt8

    if isinstance(t, ResidualInt8):
        return t
    if not _stream_i8() or not t.is_cuda:
        return t
    if t.dtype != torch.bfloat16:
        raise ValueError(
            f"int8 residual stream requires bf16 activations, got {t.dtype}")
    q, s = group_quant_rn(t.reshape(-1, t.shape[-1]))
    return ResidualInt8(
        q.view(t.shape), s.view(*t.shape[:-1], s.shape[-1]), t.dtype)


class FlintDecoderLayer(nn.Module):
    def __init__(
        self,
        config: FlintConfig,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.self_attn = FlintAttention(
            config,
            layer_idx,
            cache_config,
            quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp: FlintMLP | FlintSparseMoeBlock
        if layer_idx in config.mlp_only_layers:
            self.mlp = FlintMLP(
                config.hidden_size,
                config.intermediate_size,
                quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = FlintSparseMoeBlock(config, quant_config, prefix=f"{prefix}.mlp")
        if not isinstance(self.mlp, FlintSparseMoeBlock):
            # The INT8 payload boundary is consumed by the MoE layer's
            # _post_attention; dense-MLP layers keep the normal o_proj
            # all-reduce (otherwise the TP reduction would be skipped).
            self.self_attn.o_proj._gfx908_int8_out = False
            self.self_attn.o_proj.skip_reduce = False
            self.self_attn.o_proj._gfx908_payload_out = False
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # Fused TP4 collective: AR(o_proj partials) + residual + RMSNorm +
        # GS128 quant in one custom-AR kernel (vllm/_ar_rms_g128.so). The
        # linear returns rank-local partials; the fused call replaces the AR
        # and the post-attention norm/quant chain.
        self._fused_ar_rms = False
        if (
            isinstance(self.mlp, FlintSparseMoeBlock)
            and os.environ.get("VLLM_GFX908_FUSED_EPILOGUE", "0") == "1"
            and get_tensor_model_parallel_world_size() == 4
        ):
            self.self_attn.o_proj.skip_reduce = True
            self._fused_ar_rms = True
            self._fused_ar_max_rows = (
                get_current_vllm_config().scheduler_config
                .max_num_batched_tokens)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.self_attn.flint_decode:
            ll = self.self_attn.forward_ll(
                positions, hidden_states, residual, self.input_layernorm
            )
            if ll is not None:
                return self._post_attention(*ll)
        from vllm.model_executor.layers.residual_int8 import (
            ResidualInt8,
            residual_norm,
        )
        from vllm.model_executor.layers.rms_norm_int8_quant import (
            PREQUANT_ATTR,
        )

        if residual is None:
            if _stream_i8() and hidden_states.is_cuda:
                residual = _to_payload(hidden_states)
                hidden_states = self.input_layernorm(hidden_states)
            else:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
        elif isinstance(hidden_states, ResidualInt8):
            # Previous layer's output stayed an int8 payload; the norm
            # dequantizes version in-register (no bf16 round trip). The
            # residual payload is folded in exactly like the packed chain.
            # The CK qkv prologue consumes the per-token stash emitted by
            # the same kernel (one fewer launch per layer).
            hidden_states, residual, qpt, spt = residual_norm(
                self.input_layernorm, hidden_states, residual,
                allow_2048=True, emit_pertoken=True)
            setattr(hidden_states, PREQUANT_ATTR, (qpt, spt))
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        return self._post_attention(hidden_states, residual)

    def _post_attention(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.residual_int8 import (
            ResidualInt8,
            residual_norm,
        )
        from vllm.model_executor.layers.rms_norm_int8_quant import (
            PREQUANT_ATTR,
        )
        if isinstance(self.mlp, FlintSparseMoeBlock):
            ll = self.mlp.forward_ll(
                hidden_states, residual, self.post_attention_layernorm
            )
            if ll is not None:
                return ll

            if isinstance(hidden_states, ResidualInt8):
                try:
                    from vllm.distributed.device_communicators import (
                        residual_g128_all_reduce as _rg,
                    )
                    payload = _rg.all_reduce(hidden_states)
                    if os.environ.get(
                            "VLLM_GFX908_O_PROJ_I8_MODE") == "materialize":
                        from vllm.model_executor.layers.quantization.gptq_moe_a8w8 import (
                            residual_norm_group_quant,
                        )
                        from vllm.model_executor.layers.residual_int8 import (
                            materialize as _mat,
                        )

                        hidden = _mat(payload)
                        if isinstance(residual, ResidualInt8):
                            residual = _mat(residual)
                        normed, q, s = residual_norm_group_quant(
                            hidden, residual,
                            self.post_attention_layernorm.weight,
                            self.post_attention_layernorm.variance_epsilon)
                        res = None
                    else:
                        normed, res, q, s = residual_norm(
                            self.post_attention_layernorm, payload, residual,
                            emit_quant=True, allow_2048=True)
                    experts = getattr(
                        getattr(self.mlp, "experts", None), "routed_experts",
                        None)
                    if experts is not None:
                        experts._pre_quant = (q, s)
                    # The gate's int8 GS128 quantizer is the same kernel
                    # formula as the norm epilogue; hand it the stash too.
                    setattr(normed, PREQUANT_ATTR, (q, s))
                    if res is None:
                        res = (_mat(payload).float()
                               + residual.float()).to(residual.dtype)
                    return _to_payload(self.mlp(normed)), res
                except Exception as exc:  # noqa: BLE001 - int8-only path
                    logger.error(
                        "int8 payload chain failed (no bf16 fallback): %r",
                        exc)
                    raise
            fused = None
            if self._fused_ar_rms:
                from vllm.distributed.device_communicators.ar_rms_g128 import (
                    get_ar_rms,
                )

                fused = get_ar_rms(
                    self._fused_ar_max_rows,
                    self.post_attention_layernorm.weight.numel())
            if fused is not None:
                normed, res, q, s = fused.fused(
                    hidden_states, residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon)
                if (
                    os.environ.get("VLLM_GFX908_FE_DEBUG") == "1"
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    from vllm.distributed import get_tp_group

                    ref_ar = get_tp_group().all_reduce(hidden_states)
                    ref_normed, ref_res = self.post_attention_layernorm(
                        ref_ar, residual.clone())
                    from vllm.model_executor.layers.quantization.gptq_moe_a8w8 import (
                        group_quant_rn,
                    )

                    rq, rs = group_quant_rn(ref_normed)
                    print(
                        f"[fe-dbg] m={hidden_states.shape[0]} "
                        f"res_max="
                        f"{(res.float() - ref_res.float()).abs().max().item():.3g} "
                        f"normed_neq={(normed != ref_normed).sum().item()} "
                        f"q_neq={(q != rq).sum().item()} "
                        f"s_neq={(s != rs).sum().item()}",
                        flush=True)
                experts = getattr(getattr(self.mlp, "experts", None),
                                  "routed_experts", None)
                if experts is not None:
                    experts._pre_quant = (q, s)
                setattr(normed, PREQUANT_ATTR, (q, s))
                return _to_payload(self.mlp(normed)), res
            if self._fused_ar_rms:
                # Fallback when the fused collective is unavailable: finish
                # the all-reduce the linear skipped, then the normal chain.
                from vllm.distributed import get_tp_group

                hidden_states = get_tp_group().all_reduce(hidden_states)
            experts = getattr(getattr(self.mlp, "experts", None),
                              "routed_experts", None)
            if (
                os.environ.get("VLLM_GFX908_NORM_QUANT", "1") == "1"
                and experts is not None
                and hasattr(experts, "w13_qweight")
                and not isinstance(residual, ResidualInt8)
            ):
                # Fused residual add + RMSNorm + int8 group quant: the norm
                # output feeds the router and the experts; the quantized copy
                # is consumed by the a8w8 MoE method, which skips its own
                # prologue quant.
                from vllm.model_executor.layers.quantization.gptq_moe_a8w8 import (
                    residual_norm_group_quant,
                )

                hidden_states, q, s = residual_norm_group_quant(
                    hidden_states, residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon)
                experts._pre_quant = (q, s)
                setattr(hidden_states, PREQUANT_ATTR, (q, s))
                hidden_states = self.mlp(hidden_states)
                return _to_payload(hidden_states), residual
        if isinstance(residual, ResidualInt8):
            hidden_states, residual = residual_norm(
                self.post_attention_layernorm, hidden_states, residual,
                allow_2048=True)
        else:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if (
            isinstance(hidden_states, ResidualInt8)
            and not isinstance(self.mlp, FlintSparseMoeBlock)
            and get_tensor_model_parallel_world_size() > 1
        ):
            # The dense down-projection returns a TP partial. The routed
            # MoE has already reduced its shared and routed branches.
            from vllm.distributed.device_communicators import (
                residual_g128_all_reduce as _rgd,
            )

            hidden_states = _rgd.all_reduce(hidden_states)
        return _to_payload(hidden_states), residual


class FlintModel(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: FlintConfig = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: FlintDecoderLayer(
                config, cache_config, quant_config, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig

        self.packed_pp = (
            vllm_config.parallel_config.pipeline_parallel_size > 1
            and isinstance(quant_config, AutoGPTQConfig)
            and _stream_i8()
            and os.environ.get("VLLM_GFX908_RESIDUAL_INT8") == "1"
        )
        self.pp_dtype = vllm_config.model_config.dtype
        if self.packed_pp:
            self.make_empty_intermediate_tensors = self._make_packed_intermediates

    def _make_packed_intermediates(self, batch_size, dtype, device):
        # The runner also uses these buffers for profiling and graph capture.
        width = self.config.hidden_size
        tensors = {}
        for key in ("hidden_states", "residual"):
            tensors[key] = torch.zeros(
                batch_size, width, dtype=torch.int8, device=device
            )
            tensors[key + "_scales"] = torch.zeros(
                batch_size, width // 128, dtype=torch.float32, device=device
            )
        return IntermediateTensors(tensors)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            if self.packed_pp:
                from vllm.model_executor.layers.residual_int8 import ResidualInt8

                hidden_states = ResidualInt8(
                    hidden_states,
                    intermediate_tensors["hidden_states_scales"],
                    self.pp_dtype,
                )
                residual = ResidualInt8(
                    residual, intermediate_tensors["residual_scales"], self.pp_dtype
                )
        else:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            residual = None
        _dump = os.environ.get("VLLM_FLINT_HIDDEN_DUMP")
        _want = int(os.environ.get("VLLM_FLINT_HIDDEN_TOKENS", "0") or 0)
        _do = bool(_dump) and not getattr(self, "_hidden_dumped", False)
        if _do:
            try:
                _do = get_forward_context().attn_metadata is not None
            except Exception:  # noqa: BLE001 - debug only
                _do = False
        _saved = 0
        aux_hidden_states: list[torch.Tensor] = []
        for _li, layer in enumerate(
                self.layers[self.start_layer : self.end_layer],
                start=self.start_layer):
            hidden_states, residual = layer(positions, hidden_states, residual)
            from vllm.model_executor.layers.residual_int8 import (
                ResidualInt8 as _RI8,
            )
            from vllm.model_executor.layers.residual_int8 import (
                materialize as _mat8,
            )

            self._maybe_add_hidden_state(
                aux_hidden_states, _li + 1,
                _mat8(hidden_states) if isinstance(hidden_states, _RI8)
                else hidden_states,
                _mat8(residual) if isinstance(residual, _RI8) else residual)
            if _do:
                if torch.cuda.is_current_stream_capturing():
                    continue  # capture pass: host sync / save not allowed
                _full = _mat8(hidden_states)
                if residual is not None:
                    _full = _full + _mat8(residual)
                if _want and _full.shape[0] != _want:
                    _do = False  # dummy run for another batch size
                    continue
                if float(_full.abs().max()) == 0.0:
                    _do = False  # dummy/warmup step (zero inputs)
                else:
                    import torch.distributed as _dist
                    from vllm.distributed import get_tensor_model_parallel_rank

                    if (
                        not _dist.is_initialized()
                        or get_tensor_model_parallel_rank() == 0
                    ):
                        torch.save(_full.detach().float().cpu(),
                                   f"{_dump}.{_li}.pt")
                        _saved += 1
        if _saved:
            self._hidden_dumped = True
        if self.end_layer != len(self.layers):
            tensors = self.pack_local_aux_hidden_states(aux_hidden_states)
            for key, value in (
                ("hidden_states", hidden_states),
                ("residual", residual),
            ):
                if self.packed_pp:
                    value = _to_payload(value)
                    tensors[key] = value.codes
                    tensors[key + "_scales"] = value.scales
                else:
                    tensors[key] = value
            return IntermediateTensors(tensors)
        from vllm.model_executor.layers.residual_int8 import (
            ResidualInt8 as _RI8b,
        )
        from vllm.model_executor.layers.residual_int8 import (
            residual_norm as _rn8,
        )

        if isinstance(hidden_states, _RI8b):
            hidden_states, _ = _rn8(
                self.norm, hidden_states,
                residual if isinstance(residual, _RI8b) else
                _to_payload(residual), allow_2048=True)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)
        if self._aux_upstream_total_cached:
            remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
            aux_hidden_states = remote_aux + aux_hidden_states
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class FlintForCausalLM(nn.Module, SupportsPP, SupportsEagle3):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
            ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        }
    )
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: FlintConfig = vllm_config.model_config.hf_config
        self.config = config

        model_config = vllm_config.model_config
        self.gguf_path = find_gguf_file(
            model_config.model,
            model_config.revision,
            vllm_config.load_config.download_dir,
        )
        quant_config = vllm_config.quant_config
        if self.gguf_path is not None:
            if quant_config is not None:
                raise ValueError(
                    "Flint NVFP4 GGUF checkpoints carry their own "
                    "quantization; do not pass --quantization."
                )
            quant_config = _nvfp4_gguf_quant_config()
            vllm_config.quant_config = quant_config
            # load_weights reads the GGUF itself and never consumes the default
            # loader's (lazy) iterator; the pattern just names the right file.
            self.allow_patterns_overrides = ["*.gguf"]
        if quant_config is not None:
            quant_config.packed_modules_mapping = self.packed_modules_mapping
        self.quant_config = quant_config

        self.model = FlintModel(
            vllm_config, quant_config, prefix=maybe_prefix(prefix, "model")
        )
        self.flint_dense = _flint_kernels(quant_config)
        if self.flint_dense:
            flint_linear.install_flint_dense_kernels(self.model)
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if os.environ.get("VLLM_GFX908_LM_HEAD_I8", "1") == "1":
            # Quality probe / opt-in: replace the unquantized head method with
            # an INT8 GS128 projection (weights quantized at first use).
            from vllm.model_executor.layers.quantization.int8_lm_head import (
                Int8GS128HeadMethod,
            )

            self.lm_head.quant_method = Int8GS128HeadMethod()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model._set_aux_hidden_state_layers(layers)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        """Vocab-shard logits without the TP all-gather.

        Consumed by the batch-sharded sampler: each rank runs the head only
        for the rows it owns and the all-to-all exchanges vocab shards, so the
        per-step full-vocab gather (28.8MB/rank at C12) disappears.
        """
        return self.logits_processor(
            self.lm_head, hidden_states, skip_gather=True
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.gguf_path is not None:
            device = next(self.parameters()).device
            weights = self._apply_dequantized_scales(
                gguf_nvfp4_weights_iterator(self.gguf_path, device, _GGUF_DEQUANTIZED),
            )
            if self.flint_dense:
                weights = flint_linear.check_merged_global_scales(weights)
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def _apply_dequantized_scales(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            if name == "lm_head.weight_scale_2":
                self.logits_processor.scale = float(tensor)
            else:
                yield name, tensor
