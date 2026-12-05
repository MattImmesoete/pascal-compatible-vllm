# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 chat renderer: the shared Python-protocol renderer (:mod:`.segment_chat`)."""

from .segment_chat import SegmentChatRenderer


class Qwen4Renderer(SegmentChatRenderer):
    """Renders the Qwen4 Python chat protocol (``tokenizer_mode=qwen4``)."""
