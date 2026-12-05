# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 reasoning parser: Qwen4's reasoning_effort="off" switches thinking off."""

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.parser.qwen3 import Qwen4Parser
from vllm.reasoning import ReasoningParserManager

_VOCAB = {"<think>": 50, "</think>": 51, "<tool_call>": 60, "</tool_call>": 61,
          "<|im_start|>": 70, "<|im_end|>": 71}  # fmt: skip


@pytest.mark.parametrize(
    ("kwargs", "thinking"),
    [
        ({}, True),
        ({"reasoning_effort": "low"}, True),
        ({"reasoning_effort": "off"}, False),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "off", "enable_thinking": True}, True),  # explicit wins
        ({"enable_thinking": False}, False),
    ],
)
def test_thinking_switch(kwargs, thinking):
    parser = Qwen4Parser(make_mock_tokenizer(_VOCAB), chat_template_kwargs=kwargs)
    assert parser.thinking_enabled is thinking
    reasoning, content = parser.extract_reasoning("The answer is 4.", None)
    if thinking:
        assert reasoning == "The answer is 4." and not content
    else:
        assert reasoning is None and content == "The answer is 4."


def test_qwen4_alias_uses_the_qwen4_adapter():
    cls = ReasoningParserManager.get_reasoning_parser("qwen4")
    assert cls.__name__ == "Qwen4ParserReasoningAdapter"
