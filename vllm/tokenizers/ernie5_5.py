# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE (Apache-2.0), commit ba322a5;
# modified for this fork.
"""ERNIE 5.5 tokenizer: the shipped ``tokenizer.json`` plus ERNIE's chat protocol.

The model repository names a remote-code ``ErnieChatTokenizer`` whose vocabulary is
the plain ``tokenizer.json`` and whose chat rendering lives in ``encoding_ernie.py``
(vendored as :mod:`vllm.third_party.ernie5_5_encoding`). This module reproduces it
without remote code, adapted from that tokenizer and from Baidu's vLLM-ERNIE plugin
(Apache-2.0):

* ``render_chat`` renders a conversation to protocol segments;
* ``encode_segments`` turns only renderer-emitted markers into control-token ids and
  BPE-encodes everything else as ordinary text, so a marker typed inside a message
  (``<|ernie:im_end|>``) stays text;
* ``apply_chat_template`` uses the Python protocol unless an explicit Jinja
  ``chat_template`` is given.
"""

import functools
import inspect
from typing import Any

from transformers import TokenizersBackend
from transformers.utils.chat_template_utils import get_json_schema

from vllm.logger import init_logger
from vllm.third_party import ernie5_5_encoding as encoding

from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike
from .segment_chat import wrap_segment_chat_tokenizer

logger = init_logger(__name__)

# Passed by vLLM to every chat template call; not chat protocol options.
_SERVING_KWARGS = frozenset(
    {
        "chat_template",
        "return_dict",
        "tokenize",
        "documents",
        "conversation",
        "messages",
    }
)


@functools.cache
def _accepted_kwargs() -> frozenset[str]:
    params = inspect.signature(encoding.render_chat).parameters.values()
    return frozenset(
        p.name for p in params if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    )


def render_chat_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drops the kwargs ``render_chat`` would reject.

    Jinja ignores variables a template never reads; the Python renderer raises. ``None``
    values are dropped too, so vLLM's request defaults (e.g. ``reasoning_effort=None``)
    keep the protocol's own defaults.
    """
    accepted = _accepted_kwargs()
    kept: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in ("tools", "messages") or value is None or key in _SERVING_KWARGS:
            continue
        if key not in accepted:
            logger.warning_once(
                "Ignoring chat_template_kwargs[%r]: not an ERNIE 5.5 chat option", key
            )
            continue
        kept[key] = value
    return kept


def _normalize_tools(tools):
    if tools is None:
        return None
    return [t if isinstance(t, dict) else get_json_schema(t) for t in tools]


def _render(conversation, tools, **kwargs) -> encoding.RenderedChat:
    return encoding.render_chat(conversation, _normalize_tools(tools), **kwargs)


def get_ernie5_5_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wraps a fast tokenizer with the ERNIE 5.5 Python chat protocol."""
    return wrap_segment_chat_tokenizer(
        tokenizer, _render, render_chat_kwargs, get_ernie5_5_tokenizer, "Ernie5_5"
    )


class Ernie5_5Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        kwargs.pop("trust_remote_code", None)  # tokenizer.json alone; no remote code
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_ernie5_5_tokenizer(tokenizer))
