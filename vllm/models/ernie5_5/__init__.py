# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 (``Ernie5_5_MoeForCausalLM``) for the streamed-GGUF path.

Status: runs eagerly in plain torch (correct first, slow). Single attention rank;
pipeline parallelism splits the layers.
"""

from .model import Ernie5_5ForCausalLM

__all__ = ["Ernie5_5ForCausalLM"]
