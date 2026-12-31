"""Checks for the eager TP consistency path, without an NPU runtime."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.qwen4_tp_canonical import (
    _boundary_input,
    _projections,
    _tree,
    bind,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestCanonical(unittest.TestCase):
    def test_same_projections_and_rounded_sum(self):
        gen = torch.Generator().manual_seed(23)
        x = torch.randn(7, 256, generator=gen, dtype=torch.bfloat16)
        w = torch.randn(64, 256, generator=gen, dtype=torch.bfloat16)
        ref = None
        for tp in (4, 2):
            local = [
                _projections(a, b, 4 // tp)
                for a, b in zip(x.chunk(tp, 1), w.chunk(tp, 1))
            ]
            all_parts = torch.cat(local)
            if ref is None:
                ref = all_parts
            self.assertTrue(torch.equal(ref, all_parts))
            results = []
            for rank, value in enumerate(local):
                group = SimpleNamespace(
                    rank_in_group=rank, world_size=tp, device_group=object()
                )

                def gather(out, inp, *, group):
                    self.assertTrue(torch.equal(inp, value))
                    out.copy_(all_parts)

                with patch("torch.distributed.all_gather_into_tensor", gather):
                    results.append(_boundary_input(value, group))
            self.assertTrue(torch.equal(sum(results), _tree(ref)))
            self.assertTrue(torch.equal(sum(results), ref.float().sum(0).bfloat16()))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            _projections(torch.ones(2, 6), torch.ones(2, 6), 2)
        with self.assertRaises(ValueError):
            _tree(torch.ones(2, 3, 4, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            bind(SimpleNamespace(o_proj=None), SimpleNamespace(world_size=8), False)

    def test_no_collective_for_empty_batch(self):
        x = torch.empty(2, 0, 4, dtype=torch.bfloat16)
        self.assertEqual(
            _boundary_input(x, SimpleNamespace(world_size=2)).shape, (0, 4)
        )
