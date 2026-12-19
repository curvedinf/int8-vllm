# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization configs for Meta's ``fractional_q4`` checkpoints.

``config.json`` names one method for both Muse Glimmer 1.5 30B INT4 and its
DFlash-2 assistant. They differ in what the QAD does to activations, so the
target (``model_type == "muse_glimmer"``) is routed to ``fractional_q4_w4a8``:

* ``fractional_q4``: the drafter. W4A16, BF16 activations, on the 36 packed
  matrices (``fc``, attention and MLP projections).
* ``fractional_q4_w4a8``: the target. Per-token INT8 activation fake quant on
  the language-model projections and ``lm_head``, packed ``embed_tokens``,
  and the vision tower's ``Q4_1`` / ``Q8_0`` modules.

Everything else in the model (norms, the drafter's grouped convolutions and
candidate selector, biases) is BF16 and stays unquantized.
"""

from typing import Any

import torch

from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

# Suffixes of the packed linear layers, in vLLM module names. Draft layers are
# built with absolute layer ids (model.layers.{start}..), so names are matched
# by suffix rather than by layer number.
_DRAFT_LINEAR_SUFFIXES = (
    ".fc",
    ".self_attn.qkv_proj",
    ".self_attn.o_proj",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
)
_TARGET_LINEAR_SUFFIXES = _DRAFT_LINEAR_SUFFIXES + (".self_attn.output_gate_proj",)
_VISION_PREFIX = "vision_encoder."


def is_fractional_q4(quant_config) -> bool:
    """Whether ``quant_config`` is this package's (W4A16 drafter) config."""
    return (
        quant_config is not None
        and getattr(quant_config, "get_name", lambda: None)() == "fractional_q4"
    )


class FractionalQ4Config(QuantizationConfig):
    """``fractional_q4``: packed uint4 weights, FP16 scale and fractional
    offset per 256 columns, BF16 activations (W4A16)."""

    _method_name = "fractional_q4"

    # The checkpoint's own tensors and arithmetic are served as published.
    # The DFlash-2 drafter reads these to leave its BF16 aux surfaces alone
    # (no INT8 conversion of ``fc``, the grouped convolutions or the
    # selector) and to score candidates with Meta's reference arithmetic.
    exact_bf16_aux = True
    reference_arith = True

    def __init__(self, group_size: int = 256):
        super().__init__()
        if group_size != 256:
            raise ValueError(
                f"fractional_q4 is defined for group_size=256; got {group_size}"
            )
        self.group_size = group_size

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(group_size={self.group_size})"

    @classmethod
    def get_name(cls) -> str:
        return cls._method_name

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        # The layout is fixed by the format; nothing to read from disk.
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        if config.get("quant_method") != "fractional_q4":
            raise ValueError(
                f"fractional_q4 got quant_method {config.get('quant_method')!r}"
            )
        if config.get("bits") != 4:
            raise ValueError(f"fractional_q4 needs bits=4; got {config.get('bits')!r}")
        if config.get("format", "packed") != "packed":
            raise ValueError(
                f"fractional_q4 needs format=packed; got {config.get('format')!r}"
            )
        return cls(int(config.get("group_size", 256)))

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        # Both Muse Glimmer 1.5 INT4 checkpoints declare "fractional_q4"; the
        # target's QAD also quantizes activations and the vision tower.
        if hf_quant_cfg.get("quant_method") != "fractional_q4":
            return None
        if getattr(hf_config, "model_type", None) == "muse_glimmer":
            return "fractional_q4_w4a8"
        return None

    def _linear_method(self):
        from vllm.model_executor.layers.quantization.fractional_q4.methods import (
            FractionalQ4LinearMethod,
        )

        return FractionalQ4LinearMethod()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> object | None:
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
        )

        if isinstance(layer, ParallelLMHead):
            # The drafter shares the target's lm_head; its own placeholder
            # stays a plain weight.
            return None
        if isinstance(layer, LinearBase) and prefix.endswith(_DRAFT_LINEAR_SUFFIXES):
            return self._linear_method()
        return None


class FractionalQ4W4A8Config(FractionalQ4Config):
    """``fractional_q4_w4a8``: the Muse Glimmer 1.5 INT4 target.

    Language-model projections and ``lm_head`` take the per-token INT8
    activation fake quantization before the same packed GEMM;
    ``embed_tokens`` gathers packed rows; the vision tower holds its ``Q4_1``
    affine int4 and ``Q8_0`` int8 modules.
    """

    _method_name = "fractional_q4_w4a8"

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> object | None:
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.quantization.fractional_q4.methods import (
            FractionalQ4EmbeddingMethod,
            FractionalQ4LinearMethod,
            FractionalQ4VisionQKVMethod,
        )
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        if _VISION_PREFIX in prefix:
            if prefix.endswith(".attn.qkv_proj"):
                return FractionalQ4VisionQKVMethod()
            if prefix.endswith((".attn.o_proj", ".mlp.c_fc")):
                return FractionalQ4LinearMethod(fmt="affine")
            if prefix.endswith(".mlp.c_proj"):
                return FractionalQ4LinearMethod(fmt="int8")
            return None
        if isinstance(layer, ParallelLMHead):
            return FractionalQ4LinearMethod(quantized_act=True)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod()
        if isinstance(layer, LinearBase) and prefix.endswith(_TARGET_LINEAR_SUFFIXES):
            return FractionalQ4LinearMethod(quantized_act=True)
        return None
