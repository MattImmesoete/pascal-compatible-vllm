# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based ERNIE 5 parser.

These tests cover what is ERNIE 5 specific: the ``<ernie:tool_call>`` wrappers,
the chat-template thinking switches, the ``<|ernie:im_*|>`` turn scoping of
``is_reasoning_end``, and the registered adapters.
"""

import json
import time

import pytest
import regex as re
import xgrammar as xgr
from xgrammar import StructuralTag

from tests.parser.ernie5_5.parser_helpers import (
    collect_function_name,
    collect_tool_arguments,
    make_mock_tokenizer,
    simulate_reasoning_streaming,
    simulate_tool_streaming,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.parser.ernie5_5 import (
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    Ernie5Parser,
    Ernie5ParserReasoningAdapter,
    _has_ref,
    _resolve_refs,
    _schema_properties,
)
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.ernie5_5_tool_parser import Ernie5ToolParser
from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag

_IM_START_ID = 7
_IM_END_ID = 8
_TOOL_CALL_START_ID = 17
_TOOL_CALL_END_ID = 18
_THINK_START_ID = 19
_THINK_END_ID = 20
_TEXT_ID = 100

_TOOL_OUTPUT = (
    f"{TOOL_CALL_START}\n"
    '<invoke name="get_weather"><parameter name="city">Paris</parameter>'
    '<parameter name="days">3</parameter></invoke>\n'
    '<invoke name="get_time"><parameter name="tz">CET</parameter></invoke>\n'
    f"{TOOL_CALL_END}"
)


@pytest.fixture
def mock_tokenizer():
    return make_mock_tokenizer(
        {
            "<|ernie:im_start|>": _IM_START_ID,
            "<|ernie:im_end|>": _IM_END_ID,
            TOOL_CALL_START: _TOOL_CALL_START_ID,
            TOOL_CALL_END: _TOOL_CALL_END_ID,
            THINK_START: _THINK_START_ID,
            THINK_END: _THINK_END_ID,
        }
    )


@pytest.fixture
def parser(mock_tokenizer):
    return Ernie5Parser(mock_tokenizer)


@pytest.fixture
def tools():
    return [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="get_weather",
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                },
            ),
        ),
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="get_time",
                parameters={
                    "type": "object",
                    "properties": {"tz": {"type": "string"}},
                },
            ),
        ),
    ]


def test_adapters_registered():
    assert ReasoningParserManager.get_reasoning_parser("ernie5")
    assert ToolParserManager.get_tool_parser("ernie5")


def test_reasoning_and_content(parser, mock_request):
    reasoning, content = parser.extract_reasoning(
        f"Let me think.{THINK_END}The answer is 4.", mock_request
    )
    assert reasoning == "Let me think."
    assert content == "The answer is 4."


@pytest.mark.parametrize(
    "chat_template_kwargs",
    [
        {"enable_thinking": False},
        {"enable_thinking": "false"},
        {"options": {"thinking_mode": "close"}},
    ],
)
def test_thinking_off(mock_tokenizer, mock_request, chat_template_kwargs):
    parser = Ernie5Parser(mock_tokenizer, chat_template_kwargs=chat_template_kwargs)
    assert not parser.thinking_enabled
    assert parser.extract_reasoning("Plain answer.", mock_request) == (
        None,
        "Plain answer.",
    )
    assert parser.is_reasoning_end([_IM_START_ID, _TEXT_ID])


def test_reasoning_then_parallel_tool_calls(mock_tokenizer, mock_request, tools):
    reasoning_parser = Ernie5ParserReasoningAdapter(mock_tokenizer)
    tool_parser = Ernie5ToolParser(mock_tokenizer, tools)
    mock_request.tools = tools
    text = f"Need weather and time.{THINK_END}Checking.\n{_TOOL_OUTPUT}"

    reasoning, content = reasoning_parser.extract_reasoning(text, mock_request)
    assert reasoning == "Need weather and time."
    result = tool_parser.extract_tool_calls(content, mock_request)

    assert result.tools_called
    assert result.content == "Checking."
    assert [tc.function.name for tc in result.tool_calls] == [
        "get_weather",
        "get_time",
    ]
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "city": "Paris",
        "days": 3,
    }
    assert json.loads(result.tool_calls[1].function.arguments) == {"tz": "CET"}


def test_tool_call_ends_reasoning(mock_tokenizer, mock_request):
    reasoning_parser = Ernie5ParserReasoningAdapter(mock_tokenizer)
    reasoning, content = reasoning_parser.extract_reasoning(
        f"Calling a tool.{_TOOL_OUTPUT}", mock_request
    )
    assert reasoning == "Calling a tool."
    assert content.startswith(TOOL_CALL_START)


def test_parse_keeps_text_after_tool_call(mock_tokenizer, mock_request, tools):
    """Non-streaming ``parse`` keeps trailing text, matching streaming."""
    parser = Ernie5Parser(mock_tokenizer, tools=tools)
    mock_request.tools = tools
    reasoning, content, tool_calls = parser.parse(
        f"Think.{THINK_END}\n{_TOOL_OUTPUT}\nAfter.",
        mock_request,
        enable_auto_tools=True,
    )
    assert reasoning == "Think."
    assert content == "After."
    assert [tc.name for tc in tool_calls] == ["get_weather", "get_time"]


_CONVERT_TOOL = ChatCompletionToolsParam(
    function=FunctionDefinition(
        name="f",
        parameters={
            "type": "object",
            "$defs": {"N": {"type": "integer"}, "Slot": {"type": "object"}},
            "properties": {
                "s": {"type": "string"},
                "b": {"type": "boolean"},
                "n": {"$ref": "#/$defs/N"},
                "slot": {"$ref": "#/$defs/Slot"},
                "u": {"anyOf": [{"$ref": "#/$defs/N"}, {"type": "boolean"}]},
            },
        },
    ),
)


def _invoke(**params) -> str:
    body = "".join(f'<parameter name="{k}">{v}</parameter>' for k, v in params.items())
    return f'{TOOL_CALL_START}\n<invoke name="f">{body}</invoke>\n{TOOL_CALL_END}'


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        # null/none/nil are null for every type, string included.
        ({"s": "null", "b": "None", "n": "nil"}, {"s": None, "b": None, "n": None}),
        (
            {"b": "yes"},
            {"b": True},
        ),
        ({"b": "Off"}, {"b": False}),
        ({"b": "maybe"}, {"b": "maybe"}),
        # Local $ref, also inside anyOf, is resolved before type coercion.
        ({"n": "5", "slot": '{"start": "9:00"}'}, {"n": 5, "slot": {"start": "9:00"}}),
        ({"u": "on"}, {"u": True}),
        ({"s": "yes"}, {"s": "yes"}),
    ],
)
def test_param_conversion(mock_tokenizer, mock_request, params, expected):
    """Values convert the same way in both parse paths."""
    mock_request.tools = [_CONVERT_TOOL]
    text = _invoke(**params)

    parser = Ernie5Parser(mock_tokenizer, tools=[_CONVERT_TOOL])
    result = parser.extract_tool_calls(text, mock_request)
    assert json.loads(result.tool_calls[0].function.arguments) == expected

    parser = Ernie5Parser(
        mock_tokenizer,
        tools=[_CONVERT_TOOL],
        chat_template_kwargs={"enable_thinking": False},
    )
    results = simulate_tool_streaming(parser, mock_request, list(text))
    assert json.loads(collect_tool_arguments(results)) == expected


class TestStreaming:
    def test_reasoning(self, parser):
        reasoning, content = simulate_reasoning_streaming(
            parser, ["Let me ", "think.", THINK_END, "Done."]
        )
        assert reasoning == "Let me think."
        assert content == "Done."

    def test_tool_calls(self, mock_tokenizer, mock_request, tools):
        parser = Ernie5Parser(
            mock_tokenizer,
            tools=tools,
            chat_template_kwargs={"enable_thinking": False},
        )
        mock_request.tools = tools
        results = simulate_tool_streaming(
            parser,
            mock_request,
            [
                TOOL_CALL_START,
                "\n<invoke name=",
                '"get_weather">',
                '<parameter name="city">Par',
                'is</parameter><parameter name="days">3</parameter>',
                "</invoke>\n",
                TOOL_CALL_END,
            ],
        )
        assert collect_function_name(results) == "get_weather"
        assert json.loads(collect_tool_arguments(results)) == {
            "city": "Paris",
            "days": 3,
        }


class TestTurnBoundaries:
    """``</ernie:think>`` from a replayed assistant turn must not end reasoning in
    the current turn."""

    def test_history_think_end_is_not_end(self, parser):
        assert not parser.is_reasoning_end(
            [
                _IM_START_ID,
                _THINK_START_ID,
                _TEXT_ID,
                _THINK_END_ID,
                _TEXT_ID,
                _IM_END_ID,
                _IM_START_ID,
                _TEXT_ID,
                _THINK_START_ID,
            ]
        )

    def test_think_end_in_current_turn_is_end(self, parser):
        assert parser.is_reasoning_end(
            [_IM_START_ID, _TEXT_ID, _THINK_END_ID, _TEXT_ID]
        )


def _call(*cities: str) -> str:
    invokes = "".join(
        f'<invoke name="get_weather"><parameter name="city">{c}</parameter></invoke>\n'
        for c in cities
    )
    return f"{TOOL_CALL_START}\n{invokes}{TOOL_CALL_END}"


# One token per ASCII char, with the markers as single control tokens.
_STOP_ID = 0
_VOCAB = [chr(i) for i in range(128)]
_VOCAB[_TOOL_CALL_START_ID] = TOOL_CALL_START
_VOCAB[_TOOL_CALL_END_ID] = TOOL_CALL_END
_MARKER_IDS = {TOOL_CALL_START: _TOOL_CALL_START_ID, TOOL_CALL_END: _TOOL_CALL_END_ID}
_MARKER_RE = re.compile(f"({re.escape(TOOL_CALL_START)}|{re.escape(TOOL_CALL_END)})")


def _encode(text: str, spell_markers: bool = False) -> list[int]:
    ids: list[int] = []
    for part in _MARKER_RE.split(text):
        if part in _MARKER_IDS and not spell_markers:
            ids.append(_MARKER_IDS[part])
        else:
            ids.extend(ord(c) for c in part)
    return ids


def _grammar(
    tokenizer, tools, tool_choice="required", parallel=True
) -> xgr.CompiledGrammar:
    request = ChatCompletionRequest(
        messages=[],
        model="m",
        tools=[tool.model_dump() for tool in tools],
        tool_choice=tool_choice,
        parallel_tool_calls=parallel,
    )
    tag = Ernie5ToolParser(tokenizer, tools).get_structural_tag(request)
    assert isinstance(tag, StructuralTag)
    # vLLM validates the tag without a tokenizer.
    xgr.Grammar.from_structural_tag(tag)
    info = xgr.TokenizerInfo(_VOCAB, stop_token_ids=[_STOP_ID])
    return xgr.GrammarCompiler(info).compile_structural_tag(tag)


def _accepts(grammar, text: str, spell_markers: bool = False) -> bool:
    matcher = xgr.GrammarMatcher(grammar)
    ids = _encode(text, spell_markers) + [_STOP_ID]
    return all(matcher.accept_token(i) for i in ids) and matcher.is_terminated()


class TestStructuralTag:
    """Constrained decoding emits the ``<ernie:tool_call>`` format."""

    def test_registered(self, tools):
        assert Ernie5ToolParser.structural_tag_model == "ernie5"
        assert not Ernie5ToolParser.supports_required_and_named
        tag = get_model_structural_tag("ernie5", tools, "required", reasoning=False)
        assert isinstance(tag, StructuralTag)

    @pytest.mark.parametrize(
        "tool_choice",
        ["required", {"type": "function", "function": {"name": "get_weather"}}],
    )
    def test_required_and_named_use_native_format(
        self, mock_tokenizer, tools, tool_choice
    ):
        # The parser only reads <ernie:tool_call>, so required/named must not
        # fall back to the JSON-array constraint.
        grammar = _grammar(mock_tokenizer, tools, tool_choice)
        assert _accepts(grammar, _call("Paris"))
        assert _accepts(grammar, _call("Paris", "Rome"))
        assert not _accepts(
            grammar, '[{"name": "get_weather", "parameters": {"city": "Paris"}}]'
        )
        # The argument schema is pinned even without ``strict``.
        assert not _accepts(
            grammar,
            f'{TOOL_CALL_START}\n<invoke name="get_weather">'
            f'<parameter name="zip">1</parameter></invoke>\n{TOOL_CALL_END}',
        )

    def test_required_markers_are_control_tokens(self, mock_tokenizer, tools):
        # The streaming parser only reads the marker ids; spelled-out markers
        # would leak into content.
        grammar = _grammar(mock_tokenizer, tools)
        assert not _accepts(grammar, _call("Paris"), spell_markers=True)

    def test_parallel_tool_calls_false_allows_one_invoke(self, mock_tokenizer, tools):
        grammar = _grammar(mock_tokenizer, tools, parallel=False)
        assert _accepts(grammar, _call("Paris"))
        assert not _accepts(grammar, _call("Paris", "Rome"))

    def test_auto_strict_allows_free_text(self, mock_tokenizer, tools):
        strict = [
            t.model_copy(
                update={"function": t.function.model_copy(update={"strict": True})}
            )
            for t in tools
        ]
        grammar = _grammar(mock_tokenizer, strict, "auto")
        assert _accepts(grammar, "Just answering.")
        assert _accepts(grammar, "Checking.\n" + _call("Paris"))


def _schema_tool(properties: dict, defs: dict | None = None):
    params = {"type": "object", "properties": properties}
    if defs is not None:
        params["$defs"] = defs
    return ChatCompletionToolsParam(
        function=FunctionDefinition(name="f", parameters=params)
    )


def _diamond_defs(levels: int) -> dict:
    """D0..D{levels}; each level is anyOf of two refs to the next (2^n paths)."""
    defs: dict[str, dict] = {
        f"D{i}": {"anyOf": [{"$ref": f"#/$defs/D{i + 1}"}] * 2} for i in range(levels)
    }
    defs[f"D{levels}"] = {"type": "integer"}
    return defs


def _nested_any_of(depth: int) -> dict:
    schema: dict = {"type": "integer"}
    for _ in range(depth):
        schema = {"anyOf": [schema]}
    return schema


def _parse_args(mock_tokenizer, mock_request, tool, **params) -> dict:
    mock_request.tools = [tool]
    parser = Ernie5Parser(mock_tokenizer, tools=[tool])
    result = parser.extract_tool_calls(_invoke(**params), mock_request)
    return json.loads(result.tool_calls[0].function.arguments)


class TestSchemaCaps:
    """Client tool schemas cannot make $ref expansion explode (DISCOVERY S2)."""

    def test_small_diamond_still_resolves(self, mock_tokenizer, mock_request):
        tool = _schema_tool({"x": {"$ref": "#/$defs/D0"}}, _diamond_defs(4))
        assert _parse_args(mock_tokenizer, mock_request, tool, x="5") == {"x": 5}

    @pytest.mark.parametrize("levels", [18, 25, 40])
    def test_diamond_is_bounded(self, mock_tokenizer, mock_request, levels):
        tool = _schema_tool({"x": {"$ref": "#/$defs/D0"}}, _diamond_defs(levels))
        params = tool.function.parameters
        start = time.perf_counter()
        assert _resolve_refs(params["properties"]["x"], params) is None
        assert time.perf_counter() - start < 0.1
        start = time.perf_counter()
        # Over the cap the value is not coerced and stays a string.
        assert _parse_args(mock_tokenizer, mock_request, tool, x="5") == {"x": "5"}
        assert time.perf_counter() - start < 0.1

    def test_diamond_streaming_is_bounded(self, mock_tokenizer, mock_request):
        tool = _schema_tool({"x": {"$ref": "#/$defs/D0"}}, _diamond_defs(40))
        mock_request.tools = [tool]
        parser = Ernie5Parser(
            mock_tokenizer,
            tools=[tool],
            chat_template_kwargs={"enable_thinking": False},
        )
        start = time.perf_counter()
        results = simulate_tool_streaming(parser, mock_request, list(_invoke(x="5")))
        assert json.loads(collect_tool_arguments(results)) == {"x": "5"}
        assert time.perf_counter() - start < 2.0

    def test_cyclic_ref_terminates(self, mock_tokenizer, mock_request):
        defs = {
            "A": {"anyOf": [{"$ref": "#/$defs/B"}, {"type": "integer"}]},
            "B": {"anyOf": [{"$ref": "#/$defs/A"}]},
            "S": {"$ref": "#/$defs/S"},
        }
        tool = _schema_tool(
            {"a": {"$ref": "#/$defs/A"}, "s": {"$ref": "#/$defs/S"}}, defs
        )
        start = time.perf_counter()
        args = _parse_args(mock_tokenizer, mock_request, tool, a="7", s="7")
        assert time.perf_counter() - start < 0.1
        # The repeated $ref is left in place; the integer branch still applies.
        assert args == {"a": 7, "s": "7"}

    def test_deep_any_of_falls_back(self, mock_tokenizer, mock_request):
        tool = _schema_tool({"x": _nested_any_of(150)})
        assert _parse_args(mock_tokenizer, mock_request, tool, x="5") == {"x": "5"}
        shallow = _schema_tool({"x": _nested_any_of(10)})
        assert _parse_args(mock_tokenizer, mock_request, shallow, x="5") == {"x": 5}

    def test_helpers_survive_very_deep_nesting(self):
        deep = _nested_any_of(2000)
        assert _resolve_refs(deep, deep) is None
        assert _has_ref(deep)  # past the depth cap counts as having a ref
        assert _schema_properties(deep) == {}
