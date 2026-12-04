# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedFunction,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser
from vllm.tool_parsers.structural_tag_registry import (
    get_model_structural_tag,
    limit_to_single_tool_call,
)
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel
from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar


@pytest.fixture(scope="module")
def compiler():
    controls = ["<tool_call>", "</tool_call>", "<think>", "</think>", "<eos>"]
    tokens = [bytes([i]) for i in range(256)] + [t.encode() for t in controls]
    return GrammarCompiler(TokenizerInfo(tokens, stop_token_ids=[260]))


def accepts(compiler, tag, *parts):
    matcher = GrammarMatcher(compiler.compile_structural_tag(tag))
    ids = []
    for part in parts:
        ids.extend(part.encode() if isinstance(part, str) else [part])
    return all(matcher.accept_token(i) for i in [*ids, 260])


def tool(name, **kwargs):
    return ChatCompletionToolsParam(type="function", function={"name": name, **kwargs})


def test_qwen4_auto_uses_control_ids(compiler):
    assert Qwen4EngineToolParser.structural_tag_model == "qwen4"
    tag = get_model_structural_tag(
        "qwen4",
        [tool("lookup"), tool("ping")],
        "auto",
        False,
        strict_level=ToolStrictLevel.FUNCTION,
    )
    call = (
        256,
        "\n<function=lookup>\n<parameter=term>\nHà Nội\n</parameter>\n</function>\n",
        257,
    )
    empty = (256, "\n<function=ping>\n</function>\n", 257)
    assert accepts(compiler, tag, "ordinary <tool_call> markup")
    assert accepts(compiler, tag, *call, *empty)
    before, after = call[1].split("Hà Nội")
    assert accepts(compiler, tag, 256, before, "</tool_call>", after, 257)
    assert not accepts(compiler, tag, 256, before, 257, after, 257)
    assert not accepts(compiler, tag, 256, "lookup")
    assert not accepts(compiler, tag, 256, empty[1].replace("ping", "unlisted"), 257)
    assert not accepts(compiler, tag, 256, call[1].replace(">\nHà", ">Hà"), 257)
    assert not accepts(compiler, tag, 256, empty[1], "</tool_call>")
    assert not accepts(compiler, limit_to_single_tool_call(tag), *call, *empty)


def test_qwen4_required_named_and_reasoning(compiler):
    tools = [tool("ping"), tool("time")]
    call = (256, "\n<function=ping>\n</function>\n", 257)
    other = (256, "\n<function=time>\n</function>\n", 257)
    required = get_model_structural_tag("qwen4", tools, "required", False)
    assert accepts(compiler, required, *other, *call)
    assert not accepts(compiler, required, "plain text")
    named = ChatCompletionNamedToolChoiceParam(
        function=ChatCompletionNamedFunction(name="ping")
    )
    tag = get_model_structural_tag("qwen4", tools, named, True)
    assert accepts(compiler, tag, "considering", 259, *call)
    assert not accepts(compiler, tag, "considering", 259, *other)
    assert not accepts(compiler, tag, "considering", 259, *call, *call)


def test_qwen4_strict_parameter_schema(compiler):
    schema = {
        "type": "object",
        "properties": {"size": {"type": "integer"}},
        "required": ["size"],
        "additionalProperties": False,
    }
    tag = get_model_structural_tag(
        "qwen4", [tool("resize", parameters=schema, strict=True)], "auto", False
    )
    body = "\n<function=resize>\n<parameter=size>\n12\n</parameter>\n</function>\n"
    assert accepts(compiler, tag, 256, body, 257)
    assert not accepts(compiler, tag, 256, body.replace("12", "wide"), 257)
    assert not accepts(compiler, tag, 256, body.replace("=size>", "=width>"), 257)


def test_qwen4_request_preflight_resolves_checkpoint_ids(compiler, monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    parser = Qwen4EngineToolParser.__new__(Qwen4EngineToolParser)
    parser.vocab = {
        "<tool_call>": 256,
        "</tool_call>": 257,
        "<think>": 258,
        "</think>": 259,
    }
    request = ChatCompletionRequest(
        model="qwen4",
        messages=[{"role": "user", "content": "ping"}],
        tools=[tool("ping")],
        tool_choice="auto",
    )
    tag = parser.get_structural_tag(request, strict_level=ToolStrictLevel.FUNCTION)
    assert tag is not None
    validate_xgrammar_grammar(
        SamplingParams(
            structured_outputs=StructuredOutputsParams(
                structural_tag=tag.model_dump_json()
            )
        )
    )
    assert accepts(compiler, tag, 256, "\n<function=ping>\n</function>\n", 257)
