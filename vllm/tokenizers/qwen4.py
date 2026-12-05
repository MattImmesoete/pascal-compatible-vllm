# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 tokenizer: the BPE vocabulary as a fast tokenizer plus Qwen4's Python chat
protocol.

The Qwen4 repositories ship a remote-code tokenizer (``tokenization_qwen4.py`` on
tiktoken)
whose chat rendering lives in ``encoding_qwen4.py`` (vendored as
:mod:`vllm.third_party.qwen4_encoding`), and a ``tokenizer-compat/`` folder holding the
same vocabulary as a ``tokenizer.json`` plus a Jinja template kept "for backward
compatibility only". This mode loads that ``tokenizer.json`` (ordinary text encodes to
the
reference ids) and renders chats with the vendored protocol, segment by segment
(:mod:`.segment_chat`), so no remote code runs and a control marker typed inside a
message
stays text.

``reasoning_effort`` accepts Qwen4's values (``xhigh``, ``high``, ``low``, ``off``) and
the
OpenAI API's: ``none`` -> ``off``, ``minimal`` -> ``low``, ``medium`` -> ``high``,
``max`` -> ``xhigh``.
"""

import os
from typing import Any

from transformers import TokenizersBackend

from vllm.logger import init_logger
from vllm.third_party import qwen4_encoding as encoding

from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike
from .segment_chat import RenderedChat, wrap_segment_chat_tokenizer

logger = init_logger(__name__)

COMPAT_SUBFOLDER = "tokenizer-compat"

# OpenAI API reasoning_effort values -> Qwen4's
_EFFORT = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}
_PROTOCOL_KWARGS = frozenset(
    {
        "add_generation_prompt",
        "enable_thinking",
        "reasoning_effort",
        "preserve_thinking",
    }
)
# Passed by vLLM to every chat template call; not chat protocol options.
_SERVING_KWARGS = frozenset(
    {
        "chat_template",
        "return_dict",
        "tokenize",
        "documents",
        "conversation",
        "messages",
        "tools",
        "continue_final_message",
        "cohere_format",
    }
)


def render_chat_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """VLLM chat-template kwargs -> options of ``Qwen4ChatEncoder.encode``.

    ``None`` values are dropped (the protocol's defaults apply), OpenAI reasoning
    efforts
    are mapped to Qwen4's, unknown keys are dropped with a warning (a Jinja template
    would
    ignore them too).

    Raises:
        ValueError: For ``continue_final_message=True``, which the protocol does not
        support.

    """
    if kwargs.get("continue_final_message"):
        raise ValueError(
            "continue_final_message is not supported by the Qwen4 chat protocol"
        )
    kept: dict[str, Any] = {}
    for key, value in kwargs.items():
        if value is None or key in _SERVING_KWARGS:
            continue
        if key not in _PROTOCOL_KWARGS:
            logger.warning_once(
                "Ignoring chat_template_kwargs[%r]: not a Qwen4 chat option", key
            )
            continue
        if key == "reasoning_effort":
            value = _EFFORT.get(value, value)
        kept[key] = value
    return kept


def _render(conversation, tools, **kwargs) -> RenderedChat:
    segments = encoding.Qwen4ChatEncoder(None).encode(  # type: ignore[arg-type]
        conversation, tools, **kwargs
    )
    return RenderedChat(segments, "".join(s.text for s in segments))


def get_qwen4_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wraps the Qwen4 fast tokenizer with the Qwen4 Python chat protocol."""
    return wrap_segment_chat_tokenizer(
        tokenizer, _render, render_chat_kwargs, get_qwen4_tokenizer, "Qwen4"
    )


def is_qwen4_tokenizer_source(source: str, revision: str | None = None) -> bool:
    """True if ``source`` (directory or Hub id) ships the Qwen4 chat protocol
    (``encoding_qwen4.py``).

    Used by ``tokenizer_mode=auto``: the Qwen4Exp architecture also serves
    Qwen3.8-Flash-Next,
    whose tokenizer is a plain ``tokenizer.json`` with a Jinja template.
    """
    from vllm.transformers_utils.repo_utils import file_or_path_exists

    try:
        return file_or_path_exists(source, "encoding_qwen4.py", revision)
    except Exception:  # offline / unreachable Hub: keep the default mode
        return False


class Qwen4Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, path_or_repo_id, *args, **kwargs) -> HfTokenizer:
        kwargs.pop("trust_remote_code", None)  # tokenizer.json only; no remote code
        root = str(path_or_repo_id)
        if os.path.isdir(root) and os.path.isfile(os.path.join(root, "tokenizer.json")):
            tokenizer = TokenizersBackend.from_pretrained(root, *args, **kwargs)
        else:  # the Qwen4 repositories keep tokenizer.json in tokenizer-compat/
            tokenizer = TokenizersBackend.from_pretrained(
                root, *args, subfolder=COMPAT_SUBFOLDER, **kwargs
            )
        return get_cached_tokenizer(get_qwen4_tokenizer(tokenizer))
