# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pydantic import BaseModel
from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTokensFormat,
    TokenFormat,
    TokenTriggeredTagsFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.engine.registered_adapters import Qwen4ParserToolAdapter
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel


class Qwen4EngineToolParser(Qwen4ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "qwen4"

    def get_structural_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        *,
        reasoning: bool = False,
        strict_level: ToolStrictLevel = ToolStrictLevel.AUTO,
    ) -> StructuralTag | None:
        tag = super().get_structural_tag(
            request, reasoning=reasoning, strict_level=strict_level
        )
        if tag is not None:
            # Request validation runs before the worker attaches its vocabulary.
            # Bind only control-token fields. User schemas and text stay literal.
            self._bind_control_ids(tag.format)
        return tag

    def _bind_control_ids(self, node: BaseModel) -> None:
        def token_id(token: str | int) -> int:
            return self.vocab[token] if isinstance(token, str) else token

        if isinstance(node, TokenFormat):
            node.token = token_id(node.token)
        if isinstance(node, TokenTriggeredTagsFormat):
            node.trigger_tokens = [token_id(t) for t in node.trigger_tokens]
        if isinstance(node, (AnyTokensFormat, TokenTriggeredTagsFormat)):
            node.exclude_tokens = [token_id(t) for t in node.exclude_tokens]
        for field in type(node).model_fields:
            value = getattr(node, field)
            for child in value if isinstance(value, list) else (value,):
                if isinstance(child, BaseModel):
                    self._bind_control_ids(child)
