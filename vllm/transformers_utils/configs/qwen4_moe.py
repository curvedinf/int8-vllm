# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 MoE configuration for serving stacks predating the HF release."""

try:
    from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
except ImportError:
    from transformers import Qwen3_5MoeConfig as Qwen4ExpConfig
    from transformers import Qwen3_5MoeTextConfig as Qwen4ExpTextConfig


__all__ = ["Qwen4ExpConfig", "Qwen4ExpTextConfig", "Qwen4MoeConfig"]


try:
    from transformers import Qwen4MoeConfig
except ImportError:

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"

        def __init__(self, **kwargs):
            # The release specifies each GDN/QSA/PLE field in config.json.
            # Older Transformers builds need their own registered subconfig IDs.
            for key in ("text_config", "vision_config"):
                if isinstance(kwargs.get(key), dict):
                    kwargs[key] = kwargs[key].copy()
                    kwargs[key].pop("model_type", None)
            super().__init__(**kwargs)
