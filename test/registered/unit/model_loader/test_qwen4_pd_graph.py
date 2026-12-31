"""CPU tests for independent TP4/TP2 Decode graph capture and replay evidence."""

import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.weight_sync.qwen4_pd_forward import _graph_hits
from sglang.srt.weight_sync.qwen4_tp_runner import _decode_backend, _TP2Runner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _graph(runner, group, pool):
    return SimpleNamespace(
        model_runner=runner,
        capture_bs=[1],
        backend=SimpleNamespace(_tp_group=group, _pool=pool),
    )


class TestPDGraphs(unittest.TestCase):
    def setUp(self):
        self.parent = SimpleNamespace(eager_runner=object())
        self.outer_pool, self.outer_group = object(), object()
        self.parent.decode_cuda_graph_runner = _graph(
            self.parent, self.outer_group, self.outer_pool
        )
        self.inner_pool, self.inner_group = object(), object()
        self.context = object()
        self.tp2 = SimpleNamespace(
            decode_cuda_graph_runner=None,
            eager_runner=object(),
            model_context=nullcontext,
            init_cuda_graphs=self.capture,
        )
        self.runner = _TP2Runner(self.tp2, self.context)
        self.allocator = SimpleNamespace(
            _graph_pool_id=self.outer_pool,
            set_graph_pool_id=lambda pool: setattr(
                self.allocator, "_graph_pool_id", pool
            ),
        )
        fake_modules = {
            "sglang.srt.runtime_context": SimpleNamespace(
                get_context=lambda: self.context,
                get_parallel=lambda: SimpleNamespace(
                    tp_size=2, tp_group=self.inner_group
                ),
            ),
            "sglang.srt.distributed.device_communicators": SimpleNamespace(
                pynccl_allocator=self.allocator
            ),
        }
        patches = patch.dict(sys.modules, fake_modules)
        patches.start()
        self.addCleanup(patches.stop)

    def capture(self):
        self.allocator.set_graph_pool_id(self.inner_pool)
        self.tp2.decode_cuda_graph_runner = _graph(
            self.tp2, self.inner_group, self.inner_pool
        )

    def test_capture_once_and_restore(self):
        self.runner.capture_decode(self.parent)
        self.assertIs(self.allocator._graph_pool_id, self.outer_pool)
        self.assertIs(
            _decode_backend(self.tp2, self.inner_group)._pool, self.inner_pool
        )
        self.assertIs(
            _decode_backend(self.parent, self.outer_group)._pool, self.outer_pool
        )
        with self.assertRaisesRegex(RuntimeError, "already initialized"):
            self.runner.capture_decode(self.parent)

    def test_reject_shared_pool(self):
        self.inner_pool = self.outer_pool
        with self.assertRaisesRegex(RuntimeError, "must own"):
            self.runner.capture_decode(self.parent)

    def test_reject_shared_group_and_restore_on_error(self):
        self.inner_group = self.outer_group
        with self.assertRaisesRegex(RuntimeError, "must own"):
            self.runner.capture_decode(self.parent)
        self.assertIs(self.allocator._graph_pool_id, self.outer_pool)

    def test_reject_foreign_context(self):
        self.context = object()
        with self.assertRaisesRegex(RuntimeError, "TP2 binding"):
            self.runner.capture_decode(self.parent)
        self.assertIsNone(self.tp2.decode_cuda_graph_runner)

    def test_missing_bs_one(self):
        self.parent.decode_cuda_graph_runner.capture_bs = [2]
        with self.assertRaisesRegex(RuntimeError, "batch size one"):
            _decode_backend(self.parent, self.outer_group)

    def test_counts_only_actual_replays(self):
        with patch.dict(os.environ, SGLANG_QWEN4_PD_GRAPH="0"):
            self.assertEqual(_graph_hits([False, True, False], 3), 1)
        with patch.dict(os.environ, SGLANG_QWEN4_PD_GRAPH="1"):
            self.assertEqual(_graph_hits([], 0), 0)
            self.assertEqual(_graph_hits([True, True], 2), 2)
            with self.assertRaisesRegex(RuntimeError, "replayed 1/2"):
                _graph_hits([True, False], 2)


if __name__ == "__main__":
    unittest.main()
