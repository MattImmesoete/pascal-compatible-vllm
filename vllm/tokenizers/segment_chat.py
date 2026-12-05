# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chat protocols written in Python (no Jinja), encoded segment by segment.

Some models ship their chat format as a Python encoder that renders a conversation to
*segments*: chunks of text flagged ``allow_special`` when the renderer itself emitted
them
(role markers, think tags) and not flagged when they carry caller data. Rendering to one
string and re-tokenizing would turn a marker typed inside a message (``<|im_end|>``)
into a
control token, so the segments are encoded separately: control markers only in flagged
segments map to added-token ids, everything else goes through the BPE model with added
tokens disabled. Used by ERNIE 5.5 (:mod:`.ernie5_5`) and Qwen4 (:mod:`.qwen4`).
"""

import copy
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import regex as re
from tokenizers import Tokenizer

from .hf import HfTokenizer


class Segment(Protocol):
    @property
    def text(self) -> str: ...

    @property
    def allow_special(self) -> bool: ...


class Rendered(Protocol):
    @property
    def segments(self) -> Sequence[Segment]: ...

    @property
    def text(self) -> str: ...


@dataclass(frozen=True)
class RenderedChat:
    """A rendered conversation: its segments and their concatenated text."""

    segments: Sequence[Segment]
    text: str


# render(conversation, tools, **protocol_kwargs) -> object with .segments and .text
RenderFn = Callable[..., Rendered]


class SegmentEncoder:
    """Control markers to ids, ordinary runs through BPE with added tokens disabled."""

    def __init__(self, backend: Tokenizer) -> None:
        config = json.loads(backend.to_str())
        added = config.get("added_tokens", [])
        # Literal added tokens only: refuse flags rather than misimplement normalization
        # or whitespace handling.
        if any(
            t.get(k)
            for t in added
            for k in ("single_word", "lstrip", "rstrip", "normalized")
        ):
            raise ValueError(
                "segment encoding requires literal added tokens "
                "(no normalized/lstrip/rstrip/single_word flags)"
            )
        self.mapping = {t["content"]: t["id"] for t in added}
        self.pattern = (
            re.compile(
                "|".join(
                    re.escape(s) for s in sorted(self.mapping, key=len, reverse=True)
                )
            )
            if self.mapping
            else None
        )
        self.reserved = frozenset(self.mapping.values())
        config["added_tokens"] = []
        config["padding"] = None
        config["truncation"] = None
        self.ordinary = Tokenizer.from_str(json.dumps(config))

    def encode(self, segments: Iterable[Segment]) -> list[int]:
        runs: list[str | int] = []  # str: ordinary text run, int: control token id
        buffer: list[str] = []

        def flush():
            if buffer:
                runs.append("".join(buffer))
                buffer.clear()

        for segment in segments:
            text = segment.text
            if segment.allow_special and self.pattern is not None:
                cursor = 0
                for match in self.pattern.finditer(text):
                    if match.start() > cursor:
                        buffer.append(text[cursor : match.start()])
                    flush()
                    runs.append(self.mapping[match.group()])
                    cursor = match.end()
                text = text[cursor:]
            if text:
                buffer.append(text)
        flush()

        texts = [run for run in runs if isinstance(run, str)]
        encoded = iter(
            self.ordinary.encode_batch(texts, add_special_tokens=False) if texts else ()
        )
        ids: list[int] = []
        for run in runs:
            if isinstance(run, int):
                ids.append(run)
                continue
            run_ids = next(encoded).ids
            if not self.reserved.isdisjoint(run_ids):
                raise ValueError(
                    "An ordinary BPE run produced an added-token id; "
                    "this vocabulary cannot guarantee text isolation"
                )
            ids.extend(run_ids)
        return ids


def wrap_segment_chat_tokenizer(
    tokenizer: HfTokenizer,
    render: RenderFn,
    filter_kwargs: Callable[[dict[str, Any]], dict[str, Any]],
    reduce: Callable[[HfTokenizer], HfTokenizer],
    name: str,
) -> HfTokenizer:
    """Wraps a fast tokenizer with a Python chat protocol.

    Args:
        tokenizer: Fast tokenizer holding the protocol's vocabulary and control tokens.
        render: ``render(conversation, tools, **kwargs)`` returning an object with
            ``segments`` and ``text`` (e.g. :class:`RenderedChat`).
        filter_kwargs: Maps vLLM's chat-template kwargs to the protocol's options.
        reduce: Module-level factory re-creating the wrapper from ``tokenizer``
        (pickling to
            engine processes goes through it).
        name: Class-name prefix of the wrapper.

    Returns:
        A copy of ``tokenizer`` whose ``apply_chat_template`` uses the protocol unless
        an
        explicit Jinja ``chat_template`` is given, and which exposes ``render_chat`` and
        ``encode_segments`` to the segment renderer.

    """
    wrapped = copy.copy(tokenizer)
    segment_encoder = SegmentEncoder(tokenizer.backend_tokenizer)
    base_apply_chat_template = tokenizer.__class__.apply_chat_template

    class _SegmentChatTokenizer(tokenizer.__class__):  # type: ignore
        def render_chat(self, conversation, tools=None, **kwargs):
            return render(conversation, tools, **filter_kwargs(kwargs))

        def encode_segments(self, segments: Iterable[Segment]) -> list[int]:
            return segment_encoder.encode(segments)

        def apply_chat_template(
            self,
            conversation=None,
            tools=None,
            chat_template=None,
            add_generation_prompt=False,
            continue_final_message=False,
            tokenize=True,
            **kwargs,
        ):
            if chat_template is not None:
                # An explicit Jinja template (--chat-template) renders as in HF.
                return base_apply_chat_template(
                    self,
                    conversation,
                    tools=tools,
                    chat_template=chat_template,
                    add_generation_prompt=add_generation_prompt,
                    continue_final_message=continue_final_message,
                    tokenize=tokenize,
                    **kwargs,
                )
            if conversation is None:
                conversation = kwargs.get("messages")
            rendered = self.render_chat(
                list(conversation),
                tools,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                **kwargs,
            )
            if tokenize:
                return self.encode_segments(rendered.segments)
            return rendered.text

        def __reduce__(self):
            return reduce, (tokenizer,)

    _SegmentChatTokenizer.__name__ = f"{name}{tokenizer.__class__.__name__}"
    wrapped.__class__ = _SegmentChatTokenizer
    return wrapped
