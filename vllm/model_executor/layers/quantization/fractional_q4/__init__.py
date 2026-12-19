# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``fractional_q4``: Meta's packed INT4 checkpoints for Muse Glimmer 1.5.

``fractional_q4`` is the W4A16 DFlash-2 assistant; ``fractional_q4_w4a8`` is
the QAD target. See ``config.py`` and ``methods.py``.
"""

from vllm.model_executor.layers.quantization.fractional_q4.config import (
    FractionalQ4Config,
    FractionalQ4W4A8Config,
)

__all__ = ["FractionalQ4Config", "FractionalQ4W4A8Config"]
