# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.models.qwen4_exp.common.processing import (
    Qwen4ExpProcessingInfo,
    Qwen4MultiModalProcessor,
)


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [("qwen4_moe", [248057]), ("qwen4_exp", [248053, 248057, 248054])],
)
def test_video_replacement_with_legacy_processor(model_type, expected):
    # The native release keeps the outer vision markers around the entire
    # video even with the older HF pixel processor in the MI100 environment.
    info = Mock(spec=Qwen4ExpProcessingInfo)
    info.ctx = Mock()
    info.get_hf_config.return_value = SimpleNamespace(
        model_type=model_type,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
    )
    info.get_hf_processor.return_value = SimpleNamespace(image_token_id=248056)
    info.get_image_processor.return_value = SimpleNamespace(merge_size=2)
    processor = Qwen4MultiModalProcessor(info, Mock())
    updates = processor._get_prompt_updates({}, {}, {})
    video = next(update for update in updates if update.modality == "video")
    assert video.target == expected
