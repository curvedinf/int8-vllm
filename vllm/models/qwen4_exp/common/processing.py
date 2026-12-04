# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import ProcessorMixin

from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.transformers_utils.configs.qwen4_moe import Qwen4ExpConfig, Qwen4MoeConfig


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig | Qwen4MoeConfig:
        return self.ctx.get_hf_config((Qwen4ExpConfig, Qwen4MoeConfig))


class Qwen4MultiModalProcessor(Qwen3VLMultiModalProcessor):
    def _expands_only_video_token(self, hf_processor: ProcessorMixin) -> bool:
        # The released native encoder keeps its outer vision-start/end tokens
        # around the entire video as well as the per-frame timestamp groups.
        if self.info.get_hf_config().model_type == "qwen4_moe":
            return True
        return super()._expands_only_video_token(hf_processor)
