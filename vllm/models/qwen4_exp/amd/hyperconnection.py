# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in ``ops/hc.py``. The gfx908 C16
verifier can fuse the replicated down projection and scaled SiLU.

Hidden states between layers have shape ``[..., HC*HS]`` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import os

import torch
from torch import nn

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix,
)
from .ops.hc_decode import hc_decode_projection


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
def _hc_fused_up_mix(
    hc_count: int, hidden_size: int, lowrank: int, xn: torch.Tensor, low: torch.Tensor
) -> bool:
    """Whether the up projection and gate mix run as one kernel.

    The fused kernel handles the TP4 prefill shapes (four streams, 256-wide
    low-rank) at fp16 with at least 4096 rows; smaller batches keep the GEMM +
    gate-mix pair (the decode path has its own fused projection).
    """
    if os.environ.get("VLLM_HC_FUSED_UP_MIX", "1") == "0":
        return False
    return (
        hc_count == 4
        and hidden_size == 2048
        and lowrank == 256
        and xn.shape[0] >= 4096
        and xn.dtype == torch.float16
        and xn.shape[1] == hc_count * hidden_size
        and xn.stride(1) == 1
        and low.stride(1) == 1
    )


class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    ``combine_and_mix()`` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    ``use_combine=False`` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules. The merged replicated down and injection
    weights also feed the gfx908 decode projection when enabled.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        vllm_config = get_current_vllm_config_or_none()
        # The merged down projection is replicated at every tensor-parallel size.
        self.decode_projection = False
        if (
            use_combine
            and current_platform.is_rocm()
            and vllm_config is not None
            and vllm_config.additional_config.get("qwen4_decode_fusion", False)
            and vllm_config.scheduler_config.max_num_seqs == 16
            and config.params_dtype == torch.float16
            and (self.hc_count, self.hc_lowrank, self.hyper_hidden_size)
            == (4, 256, 8192)
        ):
            from vllm.platforms.rocm import on_gfx908

            self.decode_projection = on_gfx908()

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count]
                + ([self.pad_size] if self.pad_size else []),
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

    def _gate_mix(
        self, xn: torch.Tensor, lowrank: torch.Tensor
    ) -> torch.Tensor:
        """Block input = gated mean of the streams over up(lowrank)."""
        if _hc_fused_up_mix(
            self.hc_count, self.hidden_size, self.hc_lowrank, xn, lowrank
        ):
            return hc_up_gate_mix(
                lowrank, self.input_mix_weight_up.weight, xn, self.hc_count
            )
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    def _project(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.decode_projection and 8 <= xn.shape[0] <= 128:
            weight = self.input_mix_weight_down_block_inject.weight
            if xn.is_contiguous() and weight.is_contiguous():
                packed = hc_decode_projection(xn, weight)
                return packed[:, : self.hc_lowrank], packed[
                    :, self.hc_lowrank : self.hc_lowrank + self.hc_count
                ]

        if self.use_combine:
            packed = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = packed.split(
                (self.hc_lowrank, self.hc_count, self.pad_size), dim=-1
            )
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None
        return hc_silu(lowrank, self.hc_count), injection

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._project(xn)
        block_input = self._gate_mix(xn, lowrank)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        ``hidden_states`` is the multi-stream state from before the pending
        block's mix. Its combine with ``block_output`` is fused with this
        module's input RMSNorm.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._project(xn)
        block_input = self._gate_mix(xn, lowrank)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
