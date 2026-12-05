# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import ModelConfig, VllmConfig
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.kv_cache_layout import KVCacheLayout


def _config() -> VllmConfig:
    return VllmConfig(model_config=ModelConfig(max_model_len=1024))


def test_identical_worker_lists_keep_the_first_preference():
    names = ["BLNHC", "BLHNC"]
    assert resolve_kv_cache_layout(_config(), [names, list(names)]) is (
        KVCacheLayout.BLNHC
    )


def test_pp_stages_with_different_layer_types_use_a_common_layout():
    """A stage without QSA layers supports more layouts than one with them."""
    gdn_only = ["LBNHC", "LBHNC", "BLNHC", "BLHNC", "BHLNC", "LHBNC"]
    with_qsa = ["BLNHC", "BLHNC"]
    for lists in ([gdn_only, with_qsa], [with_qsa, gdn_only]):
        assert resolve_kv_cache_layout(_config(), lists) is KVCacheLayout.BLNHC


def test_no_common_layout_fails():
    with pytest.raises(AssertionError, match="supported by every worker"):
        resolve_kv_cache_layout(_config(), [["LBNHC"], ["BLNHC"]])
