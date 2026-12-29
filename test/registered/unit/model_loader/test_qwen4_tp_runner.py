"""CPU checks of the private single-request TP2 runner and its eager lifecycle."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.weight_sync.qwen4_tp_runner import (
    _restore_static_buffers,
    _TP2Runner,
    build_tp2_runner,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Batch:
    @classmethod
    def init_new(cls, reqs, **kwargs):
        batch = cls()
        batch.reqs = reqs
        batch.device = "cpu"
        return batch

    def prepare_for_extend(self):
        req = self.reqs[0]
        self.input_ids = None
        self.prefill_input_ids_cpu = torch.tensor(req.full_untruncated_fill_ids)
        self.mode = "prefill"

    def prepare_for_decode(self):
        self.mode = "decode"


class TestTP2Runner(unittest.TestCase):
    def setUp(self):
        self.context = object()
        self.args = object()
        self.binding = NS(context=self.context, server_args=self.args, rank=1)
        self.primary = NS(
            model=nn.Linear(3, 3), gpu_id=3, offloader=object(), dist_port=3456
        )
        self.scheduler = NS(tp_worker=NS(model_runner=self.primary))
        self.runner = Mock(
            model=nn.Linear(3, 3),
            device="cpu",
            page_size=128,
            max_total_num_tokens=128,
            model_config=NS(context_len=256),
        )
        self.runner.model_context.side_effect = nullcontext
        self.runner.forward.side_effect = self.forward
        self.runner.sample.side_effect = lambda logits, batch: logits.argmax(-1)
        self.history = []
        self.construct = Mock(return_value=self.runner)
        self.restore_offloader = Mock()
        self.model = NS(
            load_format="dummy",
            weight_cache_mode="off",
            is_startup_weight_load_overlap=False,
        )
        self.launch = Mock()
        self.sizing = Mock()
        modules = {
            "arg_groups.auto_kv_sizing": self.sizing,
            "runtime_context": NS(
                get_context=lambda: self.context,
                get_device=lambda: NS(gpu_id=3),
                get_model=lambda: self.model,
                get_parallel=lambda: NS(tp_size=2, tp_rank=1),
                get_schedule=lambda: NS(mem_fraction_static=0.93),
                get_memory=lambda: NS(disable_radix_cache=True),
                install_model_execution_configs=Mock(),
            ),
            "configs.model_config": NS(ModelConfig=Mock()),
            "configs.model_execution": NS(
                ModelRole=NS(TARGET="target"),
                model_role_scope=lambda role: nullcontext(),
                resolve_model_execution_configs=Mock(),
            ),
            "distributed": NS(bootstrap=NS(init_layer_runtime=Mock())),
            "layers.offloader": NS(set_offloader=self.restore_offloader),
            "model_executor.cuda_graph_config": NS(
                cuda_graph_fully_disabled=lambda: True
            ),
            "model_executor.model_runner": NS(ModelRunner=self.construct),
            "managers.req": NS(Req=NS),
            "managers.schedule_batch": NS(ScheduleBatch=_Batch),
            "managers.scheduler_components.post_capture_transient": NS(
                _ProbeTreeCache=NS, _prepare_launch=self.launch
            ),
            "sampling.sampling_params": NS(SamplingParams=NS),
            "speculative.spec_info": NS(SpeculativeAlgorithm=NS(NONE=None)),
            "model_executor.forward_batch_info": NS(
                ForwardBatch=NS(init_new=lambda batch, runner, **kwargs: batch)
            ),
        }
        imports = patch.dict(
            sys.modules, {f"sglang.srt.{k}": v for k, v in modules.items()}
        )
        imports.start()
        self.addCleanup(imports.stop)

    def forward(self, batch):
        self.history.append((batch.mode, batch.input_ids.tolist()))
        last = batch.input_ids[-1].item()
        logits = self.runner.model(torch.eye(3)[last : last + 1])
        return NS(logits_output=logits)

    def test_reuse_and_greedy_decode_after_inplace_weight_change(self):
        tp2 = build_tp2_runner(self.scheduler, self.binding)
        self.assertIs(tp2.model, self.runner.model)
        self.restore_offloader.assert_called_once_with(self.primary.offloader)
        self.assertEqual(self.construct.call_args.kwargs["gpu_id"], 3)
        self.assertIs(self.construct.call_args.kwargs["server_args"], self.args)
        with torch.no_grad():
            tp2.model.bias.zero_()
            tp2.model.weight.copy_(torch.eye(3).roll(1, 0))
        self.assertEqual(tp2.generate([2, 0]), [1, 2, 0, 1])
        self.assertEqual(
            self.history,
            [("prefill", [2, 0]), ("decode", [1]), ("decode", [2]), ("decode", [0])],
        )
        with torch.no_grad():
            tp2.model.weight.copy_(torch.eye(3))
        self.assertEqual(tp2.generate([1, 2], max_new_tokens=1), [2])
        self.construct.assert_called_once()
        self.sizing.decide_auto_kv_sizing.assert_called_once_with(self.args)
        self.sizing.record_auto_kv_sizing.assert_called_once_with(
            self.args, self.sizing.decide_auto_kv_sizing.return_value
        )
        self.runner.alloc_memory_pool.assert_called_once()
        self.runner.init_attention_backends.assert_called_once()
        self.runner.init_cuda_graphs.assert_called_once()
        self.assertEqual(self.runner.req_to_token_pool.clear.call_count, 2)
        self.assertEqual(self.runner.token_to_kv_pool_allocator.clear.call_count, 2)
        self.assertEqual(
            self.runner.ngram_embedding_manager.prepare_for_forward.call_count, 5
        )
        self.assertEqual(self.launch.call_count, 5)
        req = self.runner.sampling_params_pool.write.call_args.args[0][0]
        self.assertEqual(req.sampling_params.temperature, 0)
        self.assertTrue(req.sampling_params.ignore_eos)

    def test_failure_clears_both_pools(self):
        tp2 = build_tp2_runner(self.scheduler, self.binding)
        self.runner.forward.side_effect = RuntimeError("prefill failed")
        with self.assertRaisesRegex(RuntimeError, "prefill failed"):
            tp2.generate([1])
        self.runner.req_to_token_pool.clear.assert_called_once()
        self.runner.token_to_kv_pool_allocator.clear.assert_called_once()

    def test_failed_prepare_restores_primary_offloader(self):
        self.runner.init_attention_backends.side_effect = RuntimeError("backend")
        with self.assertRaisesRegex(RuntimeError, "backend"):
            build_tp2_runner(self.scheduler, self.binding)
        self.restore_offloader.assert_called_once_with(self.primary.offloader)

    def test_no_checkpoint_or_wrong_context(self):
        self.model.load_format = "safetensors"
        with self.assertRaisesRegex(ValueError, "dummy"):
            build_tp2_runner(self.scheduler, self.binding)
        self.construct.assert_not_called()
        tp2 = _TP2Runner(self.runner, self.context)
        with self.assertRaisesRegex(ValueError, "capacity"):
            tp2.generate([1] * 126)
        self.context = object()
        with self.assertRaisesRegex(RuntimeError, "binding"):
            tp2.generate([1])
        self.runner.forward.assert_not_called()

    def test_restore_only_replicated_persistent_buffers(self):
        source, target = self.primary.model, self.runner.model
        original = target.weight.detach().clone()
        for model, value in ((source, 1.0), (target, 0.0)):
            model.register_buffer("scale", torch.tensor(value))
            model.register_buffer("cache", torch.tensor(value), persistent=False)
            model.layer = nn.Module()
            model.layer.ple = nn.Module()
            model.layer.ple.ple_embedding = nn.Module()
            model.layer.ple.ple_embedding.register_buffer(
                "weight_scale", torch.tensor(value)
            )
        _restore_static_buffers(source, target)
        self.assertTrue(torch.equal(target.weight, original))
        self.assertEqual(target.scale.item(), 1.0)
        self.assertEqual(target.cache.item(), 0.0)
        self.assertEqual(target.layer.ple.ple_embedding.weight_scale.item(), 0.0)
        target.scale = torch.ones(2)
        with self.assertRaisesRegex(ValueError, "scale"):
            _restore_static_buffers(source, target)
