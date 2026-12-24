"""Check the Ascend GDN chunk buffer on CPU without importing vendor kernels."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_chunk_state_matches_recurrent_state(state_dtype):
    root = Path(__file__).resolve().parents[5]
    source = root / "python/sglang/srt/hardware_backend/npu/attention/ascend_gdn_backend.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    (method,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "chunk_gdn"]
    kernel = Mock(return_value=(None, None))
    scope = {
        "torch": torch,
        "l2norm_fwd": lambda x: x,
        "prepare_chunk_indices": Mock(return_value=range(3)),
        "chunk_gated_delta_rule": kernel,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    q, k, v = [torch.empty(130, heads, dim, dtype=torch.bfloat16) for heads, dim in [(2, 8), (2, 8), (4, 16)]]
    beta = torch.empty(130, 4, dtype=torch.bfloat16)
    state = torch.empty(2, 4, 16, 8, dtype=state_dtype)
    backend = SimpleNamespace(actual_seq_lengths=torch.tensor([64, 66], dtype=torch.int32))
    _, _, h = scope["chunk_gdn"](backend, q, k, v, beta.float(), beta, state, torch.tensor([0, 64, 130]))
    kernel.assert_called_once()
    assert all(t.dtype == torch.bfloat16 for t in kernel.call_args.args[:3])
    assert kernel.call_args.kwargs["initial_state"] is state
    assert kernel.call_args.kwargs["chunk_state"] is h
    assert h.dtype == state.dtype and h.device == state.device
    assert h.shape == (3, 4, 16, 8)
