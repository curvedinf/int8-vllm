# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve the Qwen4 PTQR image and video encoder."""

import torch
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer


class Qwen4Int8PatchEmbed(nn.Module):
    """Qwen4's strided convolution is one projection per nonoverlapping patch."""

    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.hidden_size = config.hidden_size
        width = config.in_channels * self.temporal_patch_size * self.patch_size**2
        self.proj = ReplicatedLinear(
            width,
            self.hidden_size,
            bias=True,
            quant_config=quant_config,
            return_bias=False,
            prefix=prefix + ".proj",
        )
        # Encoder graph input creation also reads the image channel count.
        self.proj.in_channels = config.in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


class Qwen4Int8VisionPositions(nn.Module):
    def __init__(self, rows: int, width: int):
        super().__init__()
        self.codes = nn.Parameter(
            torch.empty(rows, width, dtype=torch.int8), requires_grad=False
        )
        self.scales = nn.Parameter(
            torch.empty(rows, 1, dtype=torch.float16), requires_grad=False
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.codes * self.scales


class Qwen4VisionTransformer(Qwen3_VisionTransformer):
    def __init__(self, vision_config, norm_eps, quant_config, input_norm, prefix):
        super().__init__(vision_config, norm_eps, quant_config, input_norm, prefix)
        if getattr(vision_config, "ptqr_position_embedding", None) == "int8_per_row":
            self.patch_embed = Qwen4Int8PatchEmbed(
                vision_config, quant_config, prefix + ".patch_embed"
            )
            self.pos_embed = Qwen4Int8VisionPositions(
                self.num_position_embeddings, self.hidden_size
            )

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.bias.dtype
