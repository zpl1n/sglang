"""Exercise the eager Qwen4 diagnostic hooks on CPU without starting a scheduler."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.qwen4_tp_trace import Trace, traced_scheduler

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4TPTrace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trace = Trace(self.root)
        self.trace.install = Mock()
        self.runner = SimpleNamespace(model=SimpleNamespace(model=object()))
        self.parallel = SimpleNamespace(tp_rank=0)
        runtime = SimpleNamespace(get_parallel=lambda: self.parallel)
        cm = patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime})
        cm.start()
        self.addCleanup(cm.stop)

    def start(self, label):
        self.trace.start(self.runner, SimpleNamespace(input_ids=None), label)
        self.trace.enter(0, {"hidden_states": torch.ones(1, 2)})

    def test_attention_method_uses_projection_hooks(self):
        layer = torch.nn.Module()
        layer.self_attention = lambda **kwargs: None
        layer.ple = None
        layer.mlp = torch.nn.Identity()
        layer.attn_hyper_connection = Mock()
        layer.mlp_hyper_connection = Mock()
        layer.qkv_proj = torch.nn.Identity()
        layer.o_proj = torch.nn.Identity()
        model = SimpleNamespace(embed_tokens=torch.nn.Identity(), layers=[layer])
        self.start("native-peer")
        Trace.install(self.trace, model)
        x = torch.ones(2, 4)
        layer.qkv_proj(x)
        layer.o_proj(x[:, :2])
        self.assertTrue(torch.equal(self.trace.values["00.attn_in"], x))
        self.assertTrue(torch.equal(self.trace.values["00.pre_proj"], x[:, :2]))

    def test_reduce_modes_and_in_place_snapshots(self):
        for mode in ("baseline", "router32", "reduce32", "both32"):
            with self.subTest(mode=mode):
                self.trace.values.clear()
                self.start(mode + "-peer")
                group = object()
                x = torch.tensor([1.0], dtype=torch.bfloat16)
                orig = Mock(side_effect=lambda group, value: value.add_(2))
                result = self.trace.reduce(orig, group, x)
                orig.assert_called_once()
                self.assertIs(orig.call_args.args[0], group)
                expected = torch.float32 if mode in ("reduce32", "both32") else x.dtype
                self.assertEqual(orig.call_args.args[1].dtype, expected)
                self.assertIs(result, x)
                self.assertEqual(result.dtype, torch.bfloat16)
                self.assertEqual(result.item(), 3)
                result.zero_()
                self.assertEqual(self.trace.values["00.ar0.pre"].item(), 1)
                self.assertEqual(self.trace.values["00.ar0.post"].item(), 3)

    def test_pre_on_all_ranks_post_on_leader_and_per_layer_call_numbers(self):
        self.parallel.tp_rank = 1
        self.start("reduce32-first")
        x = torch.ones(1, dtype=torch.float32)
        orig = Mock(side_effect=lambda group, value: value + 2)
        for layer in (0, 0, 1):
            self.trace.enter(layer, {"hidden_states": x})
            self.assertEqual(self.trace.reduce(orig, None, x).item(), 3)
            self.assertIs(orig.call_args.args[1], x)
        self.assertEqual(x.item(), 1)
        self.assertEqual(
            set(self.trace.values), {"00.ar0.pre", "00.ar1.pre", "01.ar0.pre"}
        )

    def test_gate_promotion_precedes_actual_topk_capture(self):
        x = torch.tensor([[1, 1]], dtype=torch.bfloat16)
        gate = SimpleNamespace(
            weight=torch.tensor([[1, 0], [1, 1 / 512]], dtype=x.dtype)
        )
        auxiliary = object()
        original = (torch.ones(1, 2, dtype=x.dtype), auxiliary)
        for mode in ("baseline", "reduce32", "router32", "both32"):
            with self.subTest(mode=mode):
                self.start(mode + "-first")
                out = self.trace.on_gate(gate, (x,), original)
                if mode in ("baseline", "reduce32"):
                    self.assertIsNone(out)
                    continue
                logits, aux = out
                self.assertIs(aux, auxiliary)
                self.assertEqual(logits.dtype, torch.float32)
                self.assertGreater(logits[0, 1], logits[0, 0])
                # Preserve the backend's actual choices, even if a replay
                # or a different tie-breaking rule changed the winning ID.
                topk = SimpleNamespace(
                    topk_ids=torch.tensor([[0]]), topk_weights=torch.tensor([[0.75]])
                )
                self.trace.values.clear()
                self.assertIsNone(self.trace.on_topk(None, (x, logits), topk))
                topk.topk_ids.fill_(1)
                topk.topk_weights.zero_()
                logits.zero_()
                saved = self.trace.values
                self.assertEqual(saved["00.ids"].item(), 0)
                self.assertEqual(saved["00.weights"].item(), 0.75)
                torch.testing.assert_close(saved["00.router_in"], x)
                torch.testing.assert_close(
                    saved["00.router"], x.float() @ gate.weight.float().T
                )
        self.trace.active = False
        self.trace.values.clear()
        self.assertIsNone(self.trace.on_gate(gate, (x,), original))
        self.trace.on_topk(None, (), None)
        self.assertFalse(self.trace.values)

    def test_forward_steps_reset_on_label_change_and_cleanup_after_error(self):
        class Runner:
            model = self.runner.model

            def forward(runner, batch):
                if batch.input_ids is None:
                    raise ValueError("bad input")
                return batch.input_ids

        class Group:
            def all_reduce(group, x):
                return x

        def run():
            runner = Runner()
            control = self.root / "active"
            batch = SimpleNamespace(input_ids=torch.tensor([4, 5]))
            self.assertIs(runner.forward(batch), batch.input_ids)
            self.assertFalse(list(self.root.iterdir()))
            for label, step in (("base-a", 0), ("base-a", 1), ("both32-b", 0)):
                control.write_text(label)
                runner.forward(batch)
                path = self.root / f"{label}-{step}-0.pt"
                record = torch.load(path, weights_only=True)
                torch.testing.assert_close(record["-1.input_ids"], batch.input_ids)
                batch.input_ids.add_(1)
            self.trace.install.assert_called_once_with(runner.model.model)
            with self.assertRaisesRegex(ValueError, "bad input"):
                runner.forward(SimpleNamespace(input_ids=None))
            self.assertFalse(self.trace.active)
            self.assertFalse(self.trace.values)
            self.assertFalse((self.root / "both32-b-1-0.pt").exists())

        modules = {
            "sglang.srt.distributed.parallel_state": SimpleNamespace(
                GroupCoordinator=Group
            ),
            "sglang.srt.managers.scheduler": SimpleNamespace(run_scheduler_process=run),
            "sglang.srt.model_executor.model_runner": SimpleNamespace(
                ModelRunner=Runner
            ),
        }
        with (
            patch.dict("os.environ", QWEN4_TRACE_DIR=str(self.root)),
            patch.dict(sys.modules, modules),
            patch("sglang.test.qwen4_tp_trace.Trace", return_value=self.trace),
        ):
            traced_scheduler()

    def test_no_parent_directory_labels(self):
        for label in ("", ".", "..", "../other"):
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(ValueError, "trace label"),
            ):
                self.start(label)
        self.trace.install.assert_not_called()
