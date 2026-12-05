# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE (Apache-2.0), commit ba322a5;
# modified for this fork.
"""Renderer for chat protocols written in Python (adapted from Baidu's vLLM-ERNIE
plugin, Apache-2.0).

Models such as ERNIE 5.5 and Qwen4 ship a Python chat protocol instead of a Jinja
template.
Rendering to text and re-tokenizing would turn marker strings quoted in user or tool
text into
control tokens, so prompts are encoded segment by segment
(:mod:`vllm.tokenizers.segment_chat`):
only renderer-emitted markers become added-token ids. An explicit ``--chat-template``
(or a
trusted request ``chat_template``) renders that Jinja through :class:`HfRenderer`
instead.
"""

from vllm.config import VllmConfig
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.hf import HfTokenizer
from vllm.utils.async_utils import make_async

from .hf import HfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams


class SegmentChatRenderer(HfRenderer):
    """``HfRenderer`` that renders a tokenizer's Python chat protocol to token ids."""

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._render_ids_async = make_async(self._render_ids, executor=self._executor)

    def _uses_python_chat(self, params: ChatParams) -> bool:
        tokenizer = self.tokenizer
        return params.chat_template is None and callable(
            getattr(tokenizer, "encode_segments", None)
        )

    def _render_ids(
        self, conversation: list[ConversationMessage], params: ChatParams
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        kwargs = params.chat_template_kwargs
        try:
            # the tokenizer maps vLLM's chat-template kwargs to its protocol's options
            rendered = tokenizer.render_chat(  # type: ignore[attr-defined]
                conversation, **kwargs
            )
            return list(tokenizer.encode_segments(rendered.segments))  # type: ignore[attr-defined]
        except ValueError:
            raise
        except (TypeError, KeyError) as e:
            # Malformed request content: surface as a request error.
            raise ValueError(str(e)) from e

    @staticmethod
    def _to_prompt(token_ids: list[int], mm_data, mm_uuids) -> DictPrompt:
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if not self._uses_python_chat(params):
            return super().render_messages(messages, params)
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = self._render_ids(conversation, params)
        return conversation, self._to_prompt(token_ids, mm_data, mm_uuids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if not self._uses_python_chat(params):
            return await super().render_messages_async(messages, params)
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = await self._render_with_timeout(
            self._render_ids_async(conversation, params)
        )
        return conversation, self._to_prompt(token_ids, mm_data, mm_uuids)
