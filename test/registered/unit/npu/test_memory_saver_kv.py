"""Check the opt-in SDMA lifetime policy without allocating NPU memory."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from sglang.srt.utils import torch_memory_saver_adapter as adapter


@pytest.mark.parametrize(
    "npu, enabled, tag, resident",
    [
        (True, True, "kv_cache", True),
        (True, True, "weights", False),
        (True, True, "cuda_graph", False),
        (True, False, "kv_cache", False),
        (False, True, "kv_cache", False),
    ],
)
def test_npu_resident_kv_excludes_only_cache_regions(
    monkeypatch, npu, enabled, tag, resident
):
    saver = Mock()
    saver.region.return_value = nullcontext()
    monkeypatch.setattr(adapter, "_memory_saver", saver, raising=False)
    monkeypatch.setattr(adapter, "is_npu", lambda: npu)
    monkeypatch.setattr(adapter.envs.SGLANG_NPU_KEEP_KV_RESIDENT, "get", lambda: enabled)
    with adapter._TorchMemorySaverAdapterReal().region(tag, enable_cpu_backup=True):
        pass
    if resident:
        saver.region.assert_not_called()
    else:
        saver.region.assert_called_once_with(tag=tag, enable_cpu_backup=True)
