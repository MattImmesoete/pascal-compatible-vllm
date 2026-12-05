# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 chat renderer: the shared Python-protocol renderer (``segment_chat``)."""

from .segment_chat import SegmentChatRenderer


class Ernie5_5Renderer(SegmentChatRenderer):
    """Renders the ERNIE 5.5 Python chat protocol (``tokenizer_mode=ernie5_5``)."""
