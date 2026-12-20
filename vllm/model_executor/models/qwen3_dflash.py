# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import os
import re
from collections.abc import Iterable

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

from vllm import _custom_ops as ops
from vllm.compilation.decorators import support_torch_compile

_SPEC_ROUND = [0]


def spec_round() -> int:
    return _SPEC_ROUND[0]

from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.residual_int8 import (
    decoder_norm as residual_norm,
)
from vllm.model_executor.layers.residual_int8 import (
    final_norm,
    materialize,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.transformers_utils.repo_utils import get_hf_file_bytes
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)

from vllm.model_executor.layers.quantization.fractional_q4.config import (
    is_fractional_q4,
)

from .qwen2 import Qwen2MLP as Qwen3MLP
from .qwen3 import Qwen3ForCausalLM
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    map_draft_quant_config,
    maybe_prefix,
    process_eagle_weight,
)

logger = init_logger(__name__)

from vllm.utils import step_timeline as _step_timeline  # noqa: E402

# VLLM_STEP_TIMELINE=1: marks between the drafter's sections (nothing runs when off)
_TL = _step_timeline.enabled()


_SLIDING_ATTENTION = "sliding_attention"


class SiluMulTwoRounding(nn.Module):
    """``silu(gate)`` rounded to BF16, then the product with ``up`` rounded
    again.

    Meta's DFlash reference MLP is ``F.silu(gate) * up`` in eager BF16: two
    roundings. The fused ``SiluAndMul`` rounds once.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


def _shift_draft_quant_modules(
    quant_config: QuantizationConfig | None, start_layer_id: int
) -> None:
    """The GPTQ checkpoint names draft layers draft-relative (layers.0..N),
    but the draft model is constructed with absolute prefixes
    (layers.{start_layer_id}..) so target and draft layers never collide.
    Rewrite AutoGPTQConfig.modules_in_block_to_quantize in place so the
    layer-skip logic matches the constructed prefixes. Also attach the fused
    linear mapping, which is normally only wired up by the target loader."""
    if quant_config is None:
        return
    packed_mapping = getattr(quant_config, "packed_modules_mapping", None)
    if not packed_mapping:
        from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig

        if isinstance(quant_config, AutoGPTQConfig):
            quant_config.packed_modules_mapping = {
                "qkv_proj": ["q_proj", "k_proj", "v_proj"],
                "gate_up_proj": ["gate_proj", "up_proj"],
            }
    modules = getattr(quant_config, "modules_in_block_to_quantize", None)
    if not modules:
        return

    def shift(name: str) -> str:
        def bump(m: re.Match) -> str:
            return f"{m.group(1)}{int(m.group(2)) + start_layer_id}"

        return re.sub(r"^(.*layers\.)(\d+)(?=\.)", bump, name)

    quant_config.modules_in_block_to_quantize = [shift(m) for m in modules]


def _dflash_layer_causal(config: Qwen3Config, layer_idx: int) -> bool:
    """Resolve explicit causality before falling back to legacy layer defaults."""
    is_causal = getattr(config, "is_causal", None)
    if is_causal is not None:
        return bool(is_causal)
    override = (getattr(config, "dflash_config", None) or {}).get("causal")
    if override is not None:
        return bool(override)
    layer_types = getattr(config, "layer_types", None)
    if not layer_types:
        return False
    return layer_types[layer_idx] == _SLIDING_ATTENTION


def dflash_has_any_non_causal(config: Qwen3Config) -> bool:
    """Whether the draft needs a non-causal-capable backend, resolved from config
    (config mirror of the model's ``get_draft_attn_causal``, usable pre-build)."""
    return not all(
        _dflash_layer_causal(config, i) for i in range(config.num_hidden_layers)
    )


def _get_dflash_fc_input_size(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    assert spec_config is not None
    config = spec_config.draft_model_config.hf_config
    aux_layers = get_eagle3_aux_layers_from_config(spec_config)
    num_features_to_use = len(aux_layers) if aux_layers else config.num_hidden_layers
    target_hidden_size = (
        getattr(config, "target_hidden_size", None) or config.hidden_size
    )
    return target_hidden_size * num_features_to_use


def _resolve_layer_attention(
    config: Qwen3Config, layer_idx: int
) -> tuple[int | None, bool]:
    """Resolve ``(sliding_window, causal)`` for one DFlash draft layer.

    +----------------------+-------------------------+--------------------------------+
    | Config               | ``layer_type``          | *``causal``                    |
    +======================+=========================+================================+
    | ``layer_types``      | SWA if ``use_swa``      | True if ``layer_types[i]=SWA`` |
    |                      | else ``layer_types[i]`` | else False                     |
    +----------------------+-------------------------+--------------------------------+
    | ``layer_types=None`` | SWA                     | False                          |
    | + ``use_swa=True``   |                         |                                |
    +----------------------+-------------------------+--------------------------------+
    | ``layer_types=None`` | Full                    | False                          |
    | + ``use_swa=False``  |                         |                                |
    +----------------------+-------------------------+--------------------------------+
    * If ``dflash_config.causal`` is set, its value overrides ``causal`` for all layers.

    This is to support a varied ecosystem of checkpoints, including:
    - XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash (sets "use_swa", assumes non-causal)
    - z-lab/gemma-4-31B-it-DFlash (has mixed layer types, assumes causal only for SWA)
    - z-lab/Qwen3.5-9B-DFlash ("standard" DFlash, all full attn, assumes non-causal)
    """
    dflash_config = getattr(config, "dflash_config", None) or {}
    layer_types = getattr(config, "layer_types", None)
    use_swa = dflash_config.get("use_swa", False)

    any_sliding = False
    if layer_types is not None:
        num_sliding = sum(lt == _SLIDING_ATTENTION for lt in layer_types)
        any_sliding = num_sliding > 0
        # Mixed sliding/full attention needs multiple KV groups (V2 runner only).
        if (
            0 < num_sliding < len(layer_types)
            and not get_current_vllm_config().use_v2_model_runner
        ):
            raise NotImplementedError(
                "DFlash drafters with mixed sliding/full attention require "
                "the V2 model runner; relaunch with "
                "VLLM_USE_V2_MODEL_RUNNER=1."
            )

    # ``use_swa`` forces SWA on every layer, even an all-full ``layer_types``.
    if layer_types is None or (use_swa and not any_sliding):
        is_sliding = use_swa
    else:
        is_sliding = layer_types[layer_idx] == _SLIDING_ATTENTION

    sliding_window = None
    if is_sliding:
        sliding_window = dflash_config.get(
            "swa_window_size", getattr(config, "sliding_window", None)
        )
        if sliding_window is None:
            raise ValueError(
                "DFlash sliding attention requires a window size configured in "
                "dflash_config.swa_window_size or the top-level sliding_window."
            )

    return sliding_window, _dflash_layer_causal(config, layer_idx)


class DFlashQwen3Attention(nn.Module):
    """Attention for DFlash speculative decoding.

    Context KVs are pre-inserted into the KV cache before the forward pass.
    This layer handles only query tokens via standard attention.
    Adapted from Qwen3Attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        attention_bias: bool = False,
        add_swa_attention_sink_bias: bool = False,
        v_scale: float | None = None,
        sliding_window: int | None = None,
        causal: bool = False,
        is_neox_style: bool = True,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.v_scale = v_scale

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,  # DFlash has o_proj bias when using attention bias
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            is_neox_style=is_neox_style,
            rope_parameters=rope_parameters,
        )

        self.attention_sink_bias = (
            make_attention_sink(self.num_heads) if add_swa_attention_sink_bias else None
        )

        self.sliding_window = sliding_window
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
            sinks=self.attention_sink_bias,
        )
        self.causal = causal
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1x
            from vllm.v1.attention.backends.rocm_segmented_attn import (
                RocmSegmentedAttentionImpl,
            )

            if on_gfx1x() and isinstance(self.attn.impl, RocmSegmentedAttentionImpl):
                # Startup segmented tuning needs the draft's actual attention mode.
                # Causality is normally supplied later through attention metadata.
                self.attn.segmented_causal = causal
                speculative_config = get_current_vllm_config().speculative_config
                if (
                    speculative_config is not None
                    and speculative_config.num_speculative_tokens is not None
                ):
                    self.attn.segmented_query_limit = (
                        speculative_config.num_speculative_tokens + 1
                    )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """DFlash attention assumes that the KV cache is already populated
        with the context K/V from the target model's hidden states. This forward op
        computes attention for the query tokens only.
        See also: precompute_and_store_context_kv"""
        qkv, _ = self.qkv_proj(materialize(hidden_states))
        if _TL:
            _step_timeline.mark("d.a_qkv")
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # Per-head RMSNorm
        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(
            q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
        ).view(q_shape)
        k = self.k_norm(
            k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
        ).view(k_shape)
        if _TL:
            _step_timeline.mark("d.a_norm")

        q, k = self.rotary_emb(positions, q, k)
        if _TL:
            _step_timeline.mark("d.a_rope")

        _rd = os.environ.get("VLLM_SPEC_DEBUG_TENSORS")
        if _rd and not torch.cuda.is_current_stream_capturing():
            import pathlib as _pl

            from .qwen3_dflash import spec_round as _sr  # noqa: PLC0415
            _pl.Path(_rd).mkdir(parents=True, exist_ok=True)
            torch.save(q.detach().float().cpu(),
                       f"{_rd}/R{_sr()}_W" + str(torch.cuda.current_device()) + f"_qpostrope_{self.layer_name.replace(chr(46), chr(45))}.pt")
            torch.save(k.detach().float().cpu(),
                       f"{_rd}/R{_sr()}_W" + str(torch.cuda.current_device()) + f"_kpostrope_{self.layer_name.replace(chr(46), chr(45))}.pt")

        if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not (
            torch.cuda.is_current_stream_capturing()
        ):
            print(
                f"[SPEC-DBGD] {self.layer_name} q_abs={q.abs().max().item():.3f} "
                f"k_abs={k.abs().max().item():.3f} impl={type(self.attn.impl).__name__}",
                flush=True,
            )

        if self.v_scale is not None:
            v = v * self.v_scale
        if "attn_call" in os.environ.get("VLLM_DFLASH_ABLATE", ""):
            # Profiling: skip only the attention kernel, keep the projections.
            attn_output = torch.zeros_like(q)
        else:
            attn_output = self.attn(q, k, v)
        if _TL:
            _step_timeline.mark("d.a_kernel")
        if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not (
            torch.cuda.is_current_stream_capturing()
        ):
            print(
                f"[SPEC-DBGD] {self.layer_name} attn_out_abs="
                f"{attn_output.abs().max().item():.6f}",
                flush=True,
            )
        from vllm import envs

        # The residual-INT8 decoder seam is a Bolt/LiLiCorr text-stack
        # feature; the Qwen DFlash draft never ran it. The env flag was
        # observed arriving set in merged-stack boots with no findable
        # setter (2026-11-06 open diagnostic), so this stack pins the seam
        # off explicitly.
        if False and envs.VLLM_GFX908_RESIDUAL_INT8:
            from vllm.model_executor.layers.decoder_int8 import projection

            return projection(self.o_proj, attn_output, attention=True)
        output, _ = self.o_proj(attn_output)
        if _TL:
            _step_timeline.mark("d.a_o")
        return output


class DFlashQwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: Qwen3Config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        attn_type = AttentionType.DECODER

        # DFlash drafts store the sink-bias flag inside dflash_config; fall back
        # to the top-level attribute used by other (e.g. MiMo) configs.
        dflash_config = getattr(config, "dflash_config", None) or {}
        add_swa_attention_sink_bias = dflash_config.get(
            "attention_sink_bias",
            getattr(config, "add_swa_attention_sink_bias", False),
        )

        # Resolve this layer's attention mode (full vs sliding window, causal vs
        # non-causal) from the draft config.
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)

        # RoPE layout. The rotation applies to the draft's own Q/K, so this is
        # fixed by how the head was distilled, not by the target: a neox-trained
        # head on an interleaved target still needs neox. A mismatch is silent --
        # acceptance collapses and nothing errors -- so a checkpoint that was
        # distilled the other way has to say so here.
        is_neox_style = getattr(config, "is_neox_style", True)

        # The draft shares the target's context window. When the target runs
        # beyond the checkpoint's documented length (Flint: 512k vs 262,144),
        # the draft's rope table must span the same absolute positions.
        _max_position = config.max_position_embeddings
        _cfg = get_current_vllm_config_or_none()
        if _cfg is not None:
            _spec = _cfg.speculative_config
            _draft = _spec.draft_model_config if _spec is not None else None
            _limit = _draft.max_model_len if _draft is not None else None
            if _limit is None and _cfg.model_config is not None:
                _limit = _cfg.model_config.max_model_len
            if _limit is not None:
                _max_position = max(_max_position, _limit)

        self.self_attn = DFlashQwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=_max_position,
            num_kv_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            add_swa_attention_sink_bias=add_swa_attention_sink_bias,
            v_scale=dflash_config.get("attention_value_scale"),
            sliding_window=sliding_window,
            causal=causal,
            is_neox_style=is_neox_style,
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        if is_fractional_q4(quant_config):
            # A checkpoint served exactly as published keeps the reference
            # SwiGLU rounding.
            self.mlp.act_fn = SiluMulTwoRounding()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _TL:
            _step_timeline.mark("d.norm1")
        hidden_states, residual = residual_norm(
            self.input_layernorm, hidden_states, residual
        )

        if _TL:
            _step_timeline.mark("d.attn")
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        if _TL:
            _step_timeline.mark("d.norm2")
        hidden_states, residual = residual_norm(
            self.post_attention_layernorm, hidden_states, residual
        )
        if _TL:
            _step_timeline.mark("d.mlp")
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile
class DFlashQwen3Model(nn.Module):
    decoder_layer_cls = DFlashQwen3DecoderLayer

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={
            # Match a complete module name, including bare names and trailing
            # wildcards in quantization configs, but not e.g. midlayer_extra.
            re.compile(r"(?<![A-Za-z0-9_])midlayer(?=\.|\*|$)"): "layers.0",
            # Muse-Glimmer-30B-assistant names the aux-hidden-state encoder
            # `encoder.fc` / `encoder.output_norm_enc`; this head calls them
            # `fc` / `hidden_norm`. Same tensors and shapes, different names.
            re.compile(r"(?<![A-Za-z0-9_])encoder\.output_norm_enc(?=\.|\*|$)"): (
                "hidden_norm"
            ),
            re.compile(r"(?<![A-Za-z0-9_])encoder\.fc(?=\.|\*|$)"): "fc",
        },
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.config = speculative_config.draft_model_config.hf_config
        self.vocab_size = self.config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)
        map_draft_quant_config(
            self.quant_config,
            self.hf_to_vllm_mapper,
            prefix,
            start_layer_id,
            self.config.num_hidden_layers,
        )
        _shift_draft_quant_modules(self.quant_config, start_layer_id)

        drafter_config = getattr(self.config, "eagle_config", {})
        drafter_config.update(getattr(self.config, "dflash_config", {}))

        self.use_aux_hidden_state = drafter_config.get(
            "use_aux_hidden_state",
            getattr(self.config, "use_aux_hidden_state", True),
        )

        current_vllm_config = get_current_vllm_config()

        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        # Masked query slots are fed to the draft as `mask_token_id`. Most DFlash
        # checkpoints will have the mask embedding in the vocabulary embedding table
        # at that slot id. Some checkpoints (XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash) ship
        # with a separate mask embedding tensor to use instead. When present, we load it
        # and substitute it for embed_tokens[mask_token_id] when computing embeddings.
        self.mask_token_id = drafter_config.get(
            "mask_token_id", getattr(self.config, "mask_token_id", None)
        )
        self.mask_embedding = nn.Parameter(
            torch.zeros(
                self.config.hidden_size,
                dtype=vllm_config.speculative_config.draft_model_config.dtype,
            ),
            requires_grad=False,
        )
        self.has_separate_mask_embedding = False

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    current_vllm_config,
                    config=self.config,
                    layer_idx=layer_idx,
                    cache_config=current_vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"layers.{layer_idx + start_layer_id}"),
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        if self.use_aux_hidden_state:
            self.fc = ReplicatedLinear(
                input_size=_get_dflash_fc_input_size(
                    vllm_config,
                ),
                output_size=self.config.hidden_size,
                bias=False,
                params_dtype=vllm_config.speculative_config.draft_model_config.dtype,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "fc"),
                return_bias=False,
            )
        self.hidden_norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        self.norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # See maybe_share_target_embed: a target with normalized input
        # embeddings lends the drafter its normed lookup.
        normed_embed = getattr(self, "target_embed_input_ids", None)
        embeds = (
            normed_embed(input_ids)
            if normed_embed is not None
            else self.embed_tokens(input_ids)
        )
        if self.has_separate_mask_embedding and self.mask_token_id is not None:
            # Replace masked slots with the dedicated mask embedding.
            is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
            embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
        return embeds

    def _build_context_kv_buffers(
        self,
        layers_attn: list[nn.Module],
        has_bias: bool,
    ) -> None:
        self._hidden_norm_weight = self.hidden_norm.weight.data
        self._context_qkv_projs = [a.qkv_proj for a in layers_attn]
        self._context_q_sizes = [a.q_size for a in layers_attn]

        # KV projection weights: [num_layers * 2 * kv_size, hidden_size].
        # A quantized drafter (GPTQ int8) stores packed int8 + scales; the
        # fused projection below runs raw F.linear, so dequantize the sliced
        # K/V rows HERE (checkpoint layout — no repack/transposition to undo).
        # Mirrors the #51581 fix class from the upstream PR thread.
        def _dense_kv_rows(attn) -> torch.Tensor | None:
            # TritonW8A16 attaches the dequant hook to the layer itself
            # (see process_weights_after_loading), not to quant_method.
            deq = getattr(attn.qkv_proj, "dequant_kv_rows", None)
            if deq is not None:
                return deq(None)[attn.q_size :]  # full dense [N, K], keep KV rows
            if isinstance(attn.qkv_proj.quant_method, UnquantizedLinearMethod):
                return attn.qkv_proj.weight[attn.q_size :]
            # Packed storage the fused F.linear below cannot consume; the
            # caller falls back to running each projection through its
            # quant method.
            return None

        kv_weights = [_dense_kv_rows(a) for a in layers_attn]
        self._ckv_q: torch.Tensor | None = None
        self._ckv_s: torch.Tensor | None = None
        if any(w is None for w in kv_weights):
            # Quantized linear weights may use packed storage that cannot be
            # consumed by F.linear. Run each projection through its quant method.
            self._fused_kv_weight = None
            self._fused_kv_bias = None
        else:
            # The fused projection runs against the speculator's hidden-state
            # buffer (draft dtype); the shared target embedding is fp16 when the
            # target is, so derive the dtype from the draft config instead of the
            # (possibly shared) embedding weights.
            from vllm.config import get_current_vllm_config as _get_cfg

            _spec = _get_cfg().speculative_config
            draft_dtype = (
                _spec.draft_model_config.dtype
                if _spec is not None and _spec.draft_model_config is not None
                else self.embed_tokens.weight.dtype
            )
            dense = torch.cat(kv_weights, dim=0).to(draft_dtype)
            # NOTE: dtype ladder measured 2026-08-24 at TP4/C8 NS=15 —
            #   bf16 (checkpoint dtype): 71.2% acceptance, 11.68 acc len
            #   fp16 dense:               69.2% acceptance, 11.38 acc len
            #   int8 W8A8:                66.0% acceptance, 10.90 acc len
            # The projection's K output feeds attention after norm+RoPE, so any
            # rounding below the checkpoint's bf16 lands in every draft scoring
            # step. Default stays checkpoint-dtype dense — the sanctioned float
            # exception (with the selector codebooks).
            #
            # E8 (VLLM_GFX908_DF2_CTXKV_W8A8=1, default OFF) re-gates the int8
            # rung: that ladder predates the round-to-nearest activation
            # quantizer, and the trunc-toward-zero aiter quant it measured with
            # carried a ~10x stop-prob inflation confound. E8 pairs
            # per-channel-requantized int8 weights with pertoken_quant_rn
            # activations on the same AITER CK W8A8 custom ops the rest of the
            # stack uses, and must re-pass the acceptance gate (±1pt of the
            # bf16 baseline) before it can become default. Weight requant is
            # the exact chain from aiter_w8a16.py (AiterW8A16LinearKernel):
            # dequant -> fp32 -> wmax = abs.amax(dim=1)/127;
            # q = (dense/s).round().clamp(-127,127).to(int8).
            e8 = os.environ.get("VLLM_GFX908_DF2_CTXKV_W8A8", "0") == "1"
            gemm_op = getattr(torch.ops.vllm, "rocm_aiter_gemm_a8w8_ck", None)
            if e8 and gemm_op is not None:
                dense_f32 = dense.float()
                wmax = dense_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                self._ckv_s = (wmax / 127.0).to(torch.float32).contiguous()
                self._ckv_q = (
                    (dense_f32 / self._ckv_s)
                    .round()
                    .clamp(-127, 127)
                    .to(torch.int8)
                    .contiguous()
                )
                # While _ckv_q is live the quant path owns the GEMM and nothing
                # else reads the dense copy (the dense fallback in
                # _project_context_kv only runs without the custom op, and op
                # registration is process-static), so free it rather than hold
                # both layouts; the int8+f32-scale copy is ~25x smaller.
                logger.info(
                    "E8 ctx-KV W8A8: dense %s KV projection (%d rows, %.1f MiB) "
                    "requantized per-channel int8; dense copy freed",
                    dense.dtype,
                    dense.shape[0],
                    dense.numel() * dense.element_size() / 2**20,
                )
                self._fused_kv_weight = torch.empty(
                    0, device=dense.device, dtype=dense.dtype
                )
            else:
                if e8:
                    logger.warning_once(
                        "VLLM_GFX908_DF2_CTXKV_W8A8=1 but the AITER CK W8A8 "
                        "custom op is unavailable; ctx-KV projection stays dense"
                    )
                self._fused_kv_weight = dense
            if has_bias:
                kv_biases = [a.qkv_proj.bias[a.q_size :] for a in layers_attn]
                self._fused_kv_bias: torch.Tensor | None = torch.cat(kv_biases, dim=0)
            else:
                self._fused_kv_bias = None

        # K-norm weights stacked into one contiguous [num_layers, head_dim]
        # tensor so the per-layer K-norm runs as a single grouped kernel.
        self._k_norm_weights = torch.stack(
            [a.k_norm.weight.data for a in layers_attn], dim=0
        ).contiguous()

    def _build_fused_kv_buffers(self) -> None:
        """Build fused weight buffers for precompute_and_store_context_kv.

        Must be called after weights are loaded. Stacks the KV-projection
        weights, K-norm weights, and RoPE parameters from every attention
        layer so that precompute_and_store_context_kv can run one fused
        GEMM for all layers at once. Also aliases the weight of the hidden_norm.
        """
        layers_attn = [layer.self_attn for layer in self.layers]
        attn0 = layers_attn[0]
        has_bias = attn0.qkv_proj.bias is not None

        self._build_context_kv_buffers(layers_attn, has_bias)

        # RoPE parameters
        self._rope_head_size = attn0.rotary_emb.head_size
        self._rope_cos_sin_cache = attn0.rotary_emb.cos_sin_cache
        self._rope_is_neox = attn0.rotary_emb.is_neox_style
        # Validation that RoPE params are the same across all layers
        for attn in layers_attn[1:]:
            assert (
                attn.rotary_emb.head_size == self._rope_head_size
                and attn.rotary_emb.is_neox_style == self._rope_is_neox
            ), "All layers must have the same RoPE parameters for DFlash precomputation"

        # Layer metadata
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._rms_norm_eps = attn0.q_norm.variance_epsilon
        # Validation that all layers have the same attention config
        for attn in layers_attn[1:]:
            assert (
                attn.kv_size == self._kv_size
                and attn.head_dim == self._head_dim
                and attn.num_kv_heads == self._num_kv_heads
                and attn.q_norm.variance_epsilon == self._rms_norm_eps
            ), "All layers must have the same attn config for DFlash precomputation"

        # References to inner Attention layers for direct cache writes
        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

    def _project_context_kv(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # --- Fused KV projection (one GEMM for all layers) ---
        normed_context_states = torch.empty_like(context_states)
        ops.rms_norm(
            normed_context_states,
            context_states,
            self._hidden_norm_weight,
            self._rms_norm_eps,
        )
        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage(
                "context_norm", context=context_states, normed=normed_context_states
            )
        # E8 int8 path: RN activation quant + AITER CK W8A8 (see the ladder
        # note in _build_context_kv_buffers). Guard falls back to the dense
        # GEMM if the custom op is unavailable; quant buffers are only
        # built when the op exists, so the dense weight is present whenever
        # this fallback can actually run.
        if getattr(self, "_ckv_q", None) is not None and getattr(
            torch.ops.vllm, "rocm_aiter_gemm_a8w8_ck", None
        ) is not None:
            from vllm.model_executor.kernels.linear.mixed_precision.act_quant_rn import (
                pertoken_quant_rn,
            )

            flat = normed_context_states.reshape(
                -1, normed_context_states.shape[-1]
            ).to(torch.float16)
            x_q, x_s = pertoken_quant_rn(flat)
            all_kv_flat = torch.ops.vllm.rocm_aiter_gemm_a8w8_ck(
                x_q, self._ckv_q, x_s, self._ckv_s, torch.float16
            ).to(normed_context_states.dtype)
            if self._fused_kv_bias is not None:
                all_kv_flat = all_kv_flat + self._fused_kv_bias
            all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
        elif self._fused_kv_weight is not None:
            all_kv_flat = F.linear(
                normed_context_states, self._fused_kv_weight, self._fused_kv_bias
            )
            all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
        else:
            layer_kv = []
            for proj, q_size in zip(
                self._context_qkv_projs, self._context_q_sizes, strict=True
            ):
                qkv, _ = proj(normed_context_states)
                layer_kv.append(
                    qkv[:, q_size:].view(num_ctx, 2, num_kv_heads, head_dim)
                )
            all_kv = torch.stack(layer_kv, dim=1)

        # Single contiguous copy that separates K/V and transposes to
        # layer-major layout. Result: [2, L, num_ctx, nkv, hd] contiguous.
        # Indexing dim-0 gives contiguous [L, num_ctx, nkv, hd] for K and V.
        all_kv = all_kv.permute(2, 1, 0, 3, 4).contiguous()
        all_k = all_kv[0]  # [L, num_ctx, nkv, hd], contiguous
        all_v = all_kv[1]  # [L, num_ctx, nkv, hd], contiguous
        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage("context_projected", k=all_k, v=all_v)
        return all_k, all_v

    def _normalize_context_k(self, all_k: torch.Tensor) -> torch.Tensor:
        # --- Grouped RMSNorm K across all layers ([L, num_ctx, nkv, hd]) ---
        # The weight is selected per layer by the outermost (layer) index.
        all_k_normed = torch.empty_like(all_k)
        ops.rms_norm(
            all_k_normed,
            all_k,
            self._k_norm_weights,
            self._rms_norm_eps,
        )
        return all_k_normed

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Precompute K/V for context states write them into each layer's KV cache.

        Input context states are projected to K/V, normed, and have RoPE applied.
        Since the context shape is different than the query shape, we can't rely on the
        regular forward pass to apply torch.compile and CUDA graphs to this section.
        As such, this function is optimized to minimize the number of torch ops present:
        we use fused vLLM kernels for RMSNorm and RoPE, fuse the GEMM into one
        large projection, and avoid cloning buffers (with .contiguous()) where possible.

        When context_slot_mapping is None (e.g. during dummy_run) only
        the computation runs, and no K/V is written to cache.
        """
        if not hasattr(self, "_num_attn_layers"):
            logger.warning_once(
                "DFlash buffer initialization was skipped. If dummy weights are not "
                "in use, this may indicate an error in weight loading."
            )
            self._build_fused_kv_buffers()

        num_ctx = context_states.shape[0]
        L = self._num_attn_layers
        kv = self._kv_size
        hd = self._head_dim
        nkv = self._num_kv_heads

        if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not torch.cuda.is_current_stream_capturing():
            csm = context_slot_mapping
            if csm is not None and not isinstance(csm, list):
                csm_val = csm[:8].cpu().tolist()
            elif isinstance(csm, list) and csm and csm[0] is not None:
                csm_val = csm[0][:8].cpu().tolist()
            else:
                csm_val = "none"
            logger.info(
                "[SPEC-DBG6] ctx_states nan=%d/%d absmax=%.4f pos[:4]=%s csm[:8]=%s",
                int(context_states.isnan().sum()), context_states.numel(),
                float(context_states.abs().max()),
                context_positions[:4].cpu().tolist(),
                csm_val,
            )
            _dump_dir = os.environ.get("VLLM_SPEC_DEBUG_TENSORS")
            if _dump_dir:
                import pathlib as _pl
                _pl.Path(_dump_dir).mkdir(parents=True, exist_ok=True)
                _n = spec_round()
                torch.save(context_states.detach().float().cpu(),
                           f"{_dump_dir}/R{_n}_ctx_states.pt")
                torch.save(context_positions.detach().cpu(),
                           f"{_dump_dir}/R{_n}_ctx_pos.pt")
                _k, _v = self._project_context_kv(
                    context_states, num_ctx, L, nkv, hd)
                _w = str(torch.cuda.current_device())
                torch.save(_k.detach().float().cpu(),
                           f"{_dump_dir}/R{_n}_W{_w}_ctx_K.pt")
                torch.save(_v.detach().float().cpu(),
                           f"{_dump_dir}/R{_n}_W{_w}_ctx_V.pt")
                # NOTE: no early return — real decode rounds must still write
                # the KV cache; the dump-only synthetic round is retired.

        all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)
        all_k_normed = self._normalize_context_k(all_k)

        # --- Fused RoPE across all layers ---
        # View as [L * num_ctx, kv] so RoPE sees one big batch (no copy).
        # In-place RoPE: pass K as the "query" arg with key=None.
        all_k_flat = all_k_normed.view(L * num_ctx, kv)
        positions_repeated = context_positions.repeat(L)
        cos_sin_cache = self._rope_cos_sin_cache
        if cos_sin_cache.dtype != all_k_flat.dtype:
            cos_sin_cache = cos_sin_cache.to(dtype=all_k_flat.dtype)
        ops.rotary_embedding(
            positions_repeated,
            all_k_flat,
            None,
            self._rope_head_size,
            cos_sin_cache,
            self._rope_is_neox,
        )

        if context_slot_mapping is None:
            return

        v_scale = getattr(self.layers[0].self_attn, "v_scale", None)
        if v_scale is not None:
            all_v.mul_(v_scale)

        # --- Per-layer cache insert ---
        all_k_final = all_k_flat.view(L, num_ctx, nkv, hd)
        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage(
                "context_ready",
                k=all_k_final,
                v=all_v,
                positions=context_positions,
            )
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for i in range(L):
            slot_mapping = (
                context_slot_mapping[i] if per_layer else context_slot_mapping
            )
            if slot_mapping is None:
                continue  # dummy run: skip cache ops
            attn = self._attn_layers[i]
            kv_cache = attn.kv_cache
            attn.impl.do_kv_cache_update(
                attn,
                all_k_final[i],
                all_v[i],
                kv_cache,
                slot_mapping,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        # The embedding may be shared with the target (fp16 when the target
        # is); upcast to the drafter's dtype so the first layer's conv
        # projection and norms see a uniform dtype. Lossless for bf16 drafts.
        hidden_states = input_embeds.to(self.norm.weight.dtype)

        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage(
                "query_embedding",
                hidden=hidden_states,
                input_ids=input_ids,
                positions=positions,
            )

        if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not (
            torch.cuda.is_current_stream_capturing()
        ):
            ids = input_ids[:8]
            print(
                f"[SPEC-DBG8] embed nan={int(hidden_states.isnan().sum())}/"
                f"{hidden_states.numel()} absmax={float(hidden_states.abs().max()):.3f} "
                f"ids[:8]={ids.cpu().tolist()} pos[:8]={positions[:8].cpu().tolist()}",
                flush=True,
            )
            _dump_dir = os.environ.get("VLLM_SPEC_DEBUG_TENSORS")
            if _dump_dir:
                import pathlib as _pl
                _SPEC_ROUND[0] += 1
                _pl.Path(_dump_dir).mkdir(parents=True, exist_ok=True)
                _n = _SPEC_ROUND[0]
                torch.save(hidden_states.detach().float().cpu(),
                           f"{_dump_dir}/R{_n}_query_embed.pt")
                torch.save(input_ids.detach().cpu(), f"{_dump_dir}/R{_n}_query_ids.pt")
                torch.save(positions.detach().cpu(), f"{_dump_dir}/R{_n}_query_pos.pt")

        if _TL:
            _step_timeline.mark("d.embed")
        residual = None
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            if os.environ.get("VLLM_DFLASH_AUDIT"):
                from vllm import quant_audit_recorder as _qa

                _qa.record_dflash_stage(
                    f"layer{layer_idx}_output",
                    hidden=hidden_states,
                    residual=materialize(residual),
                )
            if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not (
                torch.cuda.is_current_stream_capturing()
            ):
                hs8 = hidden_states[:8].reshape(8, -1)
                print(
                    f"[SPEC-DBG9] L{layer_idx} nan={int(hidden_states.isnan().sum())}/"
                    f"{hidden_states.numel()} absmax={float(hidden_states.abs().max()):.3f} "
                    f"row0[:4]={hs8[0, :4].cpu().tolist()} "
                    f"row1[:4]={hs8[1, :4].cpu().tolist()}",
                    flush=True,
                )
        if _TL:
            _step_timeline.mark("d.final_norm")
        hidden_states = final_norm(self.norm, hidden_states, residual)
        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage("backbone_output", hidden=hidden_states)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class DFlashQwen3ForCausalLM(Qwen3ForCausalLM):
    # The last pipeline stage shares the target embedding unless a checkpoint
    # supplies a draft copy (process_eagle_weight sets this flag when loading).
    has_own_embed_tokens = False
    model_cls = DFlashQwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = self.model_cls(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            quant_config=(
                get_draft_quant_config(vllm_config)
                if getattr(self.config, "has_own_lm_head", False)
                else None
            ),
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size, scale=logit_scale
        )
        target_vocab_size = vllm_config.model_config.get_vocab_size()
        if self.config.draft_vocab_size != target_vocab_size:
            self.draft_id_to_target_id = nn.Parameter(
                torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
                requires_grad=False,
            )
        else:
            self.draft_id_to_target_id = None

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: NestedTensors | None = None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def get_draft_attn_causal(self) -> list[bool]:
        """Per-layer attention causality, aligned with
        get_draft_kv_cache_layer_names."""
        return [layer.self_attn.causal for layer in self.model.layers]

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if self.draft_id_to_target_id is None:
            return logits

        base = torch.arange(self.config.draft_vocab_size, device=logits.device)
        targets = base + self.draft_id_to_target_id
        logits_new = logits.new_full(
            (logits.shape[0], self.config.vocab_size),
            float("-inf"),
        )
        logits_new[:, targets] = logits
        return logits_new

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Precompute projected + RoPE'd K/V and write to cache."""
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def combine_hidden_states(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if not self.model.use_aux_hidden_state:
            return hidden_states
        needs_squeeze = hidden_states.dim() == 1
        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        expected = self.model.fc.input_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DFlash drafter expects {expected} concatenated aux hidden "
                f"features but received {hidden_states.shape[-1]}. This usually "
                "means the draft model's target_layer_ids reference layers that "
                "do not exist in the target model (incompatible draft/target pair)."
            )
        # Packed checkpoints store fc.weight as uint8. Its storage dtype is
        # unrelated to the floating activation dtype; casting to it destroys
        # the target context (including negative and fractional features).
        hidden_states = hidden_states.to(self.draft_model_config.dtype)
        result = self.model.fc(hidden_states)
        if needs_squeeze:
            result = result.squeeze(0)
        return result

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        model_weights = {}
        includes_draft_id_mapping = False
        includes_embed_tokens = False
        for name, loaded_weight in weights:
            assert "mask_hidden" not in name, (
                "DFlash embeds masked slots via mask_token_id (optionally "
                "overridden by a mask_embedding.pt file); it should not ship a "
                "mask_hidden weight."
            )
            if "t2d" in name:
                continue
            if "d2t" in name:
                name = name.replace("d2t", "draft_id_to_target_id")
                includes_draft_id_mapping = True
            elif "lm_head" not in name:
                name = "model." + name
            if "embed_tokens" in name:
                includes_embed_tokens = True
            model_weights[name] = loaded_weight
            process_eagle_weight(self, name)

        # Route the separately-trained mask embedding (if shipped) through the
        # standard weight loader alongside the rest of the draft weights.
        mask_embedding = self._read_mask_embedding()
        if mask_embedding is not None:
            model_weights["model.mask_embedding"] = mask_embedding
            self.model.has_separate_mask_embedding = True

        orig_to_new_substr: dict[str, None] = {}
        if not includes_draft_id_mapping:
            orig_to_new_substr["draft_id_to_target_id"] = None
        if not includes_embed_tokens:
            orig_to_new_substr["embed_tokens"] = None
        if not self.model.use_aux_hidden_state:
            orig_to_new_substr["fc."] = None
        if not self.model.has_separate_mask_embedding:
            orig_to_new_substr["mask_embedding"] = None
        mapper = WeightsMapper(orig_to_new_substr=orig_to_new_substr)
        loader = AutoWeightsLoader(self)
        loader.load_weights(model_weights.items(), mapper=mapper)

    def process_weights_after_loading(self) -> None:
        # Model-level post-load hook (called by the loader after per-layer
        # quant finalize): TritonW8A16 attaches layer.dequant_kv_rows and
        # repacks to kernel layout in its own process_weights_after_loading,
        # so the fused context-KV buffers must be built only after that.
        self.model._build_fused_kv_buffers()
        # DFlash2-specific W8A8 surfaces (conv kernel_projection, selector
        # hidden_projection); no-ops on plain DFlash modules.
        from vllm.model_executor.models.qwen3_dflash2 import (
            CandidateSelector,
            DFlashGroupedConv,
        )

        for module in self.modules():
            if isinstance(module, (DFlashGroupedConv, CandidateSelector)):
                module.process_weights_after_loading()
        # The aux-hidden `fc` squeeze is the last bf16 GEMM in the draft:
        # quantize it to int8 W8A8 at load (per-channel weights, per-token
        # int8 activations), matching the other draft surfaces.
        # A fractional_q4 draft serves its packed ``fc`` exactly as published.
        if (
            getattr(self.model, "use_aux_hidden_state", False)
            and os.environ.get("VLLM_GFX908_DF2_W8A8", "1") == "1"
            and not is_fractional_q4(self.model.quant_config)
        ):
            from vllm.model_executor.layers.quantization.int8_linear import (
                install_int8_linear,
            )

            install_int8_linear(self.model.fc, name="draft.fc")
        if os.environ.get("VLLM_SPEC_DEBUG_DUMP"):
            w = self.model._fused_kv_weight
            hs = self.model._hidden_norm_weight
            if w is not None and w.numel():
                logger.info(
                    "[SPEC-DBG5] fused_kv nan=%d/%d absmax=%.4f hidden_norm nan=%d/%d",
                    int(w.isnan().sum()), w.numel(), float(w.abs().max()),
                    int(hs.isnan().sum()), hs.numel(),
                )
            elif self.model._ckv_q is not None:
                # E8 freed the dense copy; dump the int8 requant instead.
                q = self.model._ckv_q
                logger.info(
                    "[SPEC-DBG5] fused_kv e8-int8 sat=%d/%d absmax=%d "
                    "ws_absmax=%.4f hidden_norm nan=%d/%d",
                    int((q == -127).sum()), q.numel(), int(q.abs().max()),
                    float(self.model._ckv_s.abs().max()),
                    int(hs.isnan().sum()), hs.numel(),
                )

    def _read_mask_embedding(self) -> torch.Tensor | None:
        """Checks for an override mask embedding in `mask_embedding.pt` and returns it.

        Some checkpoints ship a separately-trained mask embedding for the mask token,
        which we use to overwrite the embedding for `mask_token_id`. This helper
        checks for the file, loads the pytorch tensor, and returns the embedding to use.

        Returns None if the override file is not present.
        """
        mask_token_id = self.model.mask_token_id
        if mask_token_id is None:
            return None

        MASK_EMBEDDING_FILENAME = "mask_embedding.pt"
        data = get_hf_file_bytes(
            MASK_EMBEDDING_FILENAME,
            self.draft_model_config.model,
            self.draft_model_config.revision,
        )
        if data is None:
            return None

        state = torch.load(io.BytesIO(data), weights_only=True)
        if isinstance(state, dict):
            if state.get("mask_token_id", mask_token_id) != mask_token_id:
                raise ValueError(
                    f"{MASK_EMBEDDING_FILENAME} mask_token_id does not match "
                    f"dflash_config.mask_token_id ({mask_token_id}). "
                    f"Got {state.get('mask_token_id')}."
                )
            state = state["embedding"]

        logger.info(
            "Loaded DFlash mask embedding for mask_token_id %s from %s",
            mask_token_id,
            MASK_EMBEDDING_FILENAME,
        )
        return state.reshape(-1)
