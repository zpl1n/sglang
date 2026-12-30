"""Unit checks for mixed-TP transactions without hardware or an HTTP server."""

import json
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.weight_sync import qwen4_inplace as switch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Qwen4ExpForConditionalGeneration(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones((2, 4), dtype=torch.bfloat16))
        self.config = SimpleNamespace(vocab_size=200)
        self.quant_config = None


class TestInplaceTP(unittest.TestCase):
    def setUp(self):
        self.state = switch.InplaceTP()
        self.tp4 = Qwen4ExpForConditionalGeneration()
        runner = SimpleNamespace(model=self.tp4, device="npu", dtype=torch.bfloat16)
        self.manager = SimpleNamespace(
            scheduler=SimpleNamespace(feed_watchdog=Mock()),
            tp_worker=SimpleNamespace(model_runner=runner),
            draft_worker=None,
            _session=None,
            offload_tags=set(),
            flush_cache=Mock(return_value=True),
            is_fully_idle=Mock(return_value=True),
        )
        self.parallel = SimpleNamespace(
            tp_size=4,
            tp_rank=0,
            pp_size=1,
            attn_dcp_size=1,
            attn_tp_size=4,
            moe_tp_size=4,
            num_dp_ranks=1,
            tp_group=SimpleNamespace(device_group=object()),
        )
        self.tp2 = SimpleNamespace(
            model=Qwen4ExpForConditionalGeneration(),
            generate=Mock(return_value=[1, 2, 3, 4]),
        )
        self.build = Mock(
            return_value=(
                SimpleNamespace(activate=nullcontext, rank=0, replica=0),
                self.tp2,
            )
        )
        self.transfer = Mock(return_value={"param_count": 1})
        for cm in [
            patch.dict(os.environ, SGLANG_QWEN4_INPLACE_TP="1"),
            patch.object(switch, "_build", self.build),
            patch.object(switch, "_sync"),
            patch.object(switch, "_transfer", self.transfer),
        ]:
            cm.start()
            self.addCleanup(cm.stop)

    def rpc(self, action="roundtrip", gather=lambda x: [x] * 4, **kwargs):
        if action == "roundtrip":
            kwargs.setdefault("input_ids", "[1,2,3]")
        return self.state.run(
            self.manager, self.parallel, dict(action=action, **kwargs), gather
        )

    def test_prepare_once_four_way_transaction(self):
        self.rpc("prepare")
        self.rpc("prepare")
        for i in range(2):
            result = self.rpc()
            self.assertEqual(result["round"], i + 1)
            self.assertEqual(result["tp2_generate"][0]["result"], [1, 2, 3, 4])
            json.dumps(result, allow_nan=False)
        self.build.assert_called_once()
        self.assertEqual(self.tp2.generate.call_count, 2)
        self.assertEqual(
            [c.kwargs["source_tp"] for c in self.transfer.call_args_list], [4, 2, 4, 2]
        )
        for i, call in enumerate(self.transfer.call_args_list):
            self.assertIs(call.kwargs["group"], self.parallel.tp_group.device_group)
            self.assertEqual(call.kwargs["verify_reference"], i % 2 == 1)
            self.assertTrue(call.kwargs["verify"])
            self.assertIs(call.args[0], self.tp2.model if i % 2 else self.tp4)

    def test_reject_before_mutation(self):
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            self.rpc()
        with patch.dict(os.environ, SGLANG_QWEN4_INPLACE_TP="0"):
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                self.rpc("prepare")
        for ids in ("[true]", "[-1]", "[200]", "[]", "null", "not-json"):
            with self.assertRaises(RuntimeError):
                self.rpc(input_ids=ids)
        self.manager.is_fully_idle.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Drain"):
            self.rpc("prepare")
        self.transfer.assert_not_called()
        self.build.assert_not_called()

    def test_changed_storage_fails_closed(self):
        self.rpc("prepare")
        self.tp4.weight = torch.nn.Parameter(self.tp4.weight.clone())
        with self.assertRaisesRegex(RuntimeError, "storage"):
            self.rpc()
        self.transfer.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Discard"):
            self.rpc("prepare")

    def test_remote_failure_skips_inference_and_return(self):
        self.rpc("prepare")

        def vote(x):
            rows = [x] * 4
            if x["result"] == self.transfer.return_value:
                rows[-1] = dict(x, error="copy error")
            return rows

        with self.assertRaisesRegex(RuntimeError, "rank 3: copy error"):
            self.rpc(gather=vote)
        self.assertEqual(self.transfer.call_count, 1)
        self.tp2.generate.assert_not_called()

    def test_replica_divergence(self):
        self.rpc("prepare")

        def vote(x):
            rows = [x] * 4
            if x["result"] == [1, 2, 3, 4]:
                rows[2] = dict(x, result=[1, 2, 3, 9])
            return rows

        with self.assertRaisesRegex(RuntimeError, "different"):
            self.rpc(gather=vote)
        self.assertEqual(self.transfer.call_count, 1)

    def test_cache_invalidation_required(self):
        self.manager.flush_cache.return_value = False
        with self.assertRaisesRegex(RuntimeError, "invalidate"):
            self.rpc("prepare")
        self.build.assert_not_called()

    def test_pd_cannot_skip_validation_or_interleave_layouts(self):
        self.rpc("prepare")
        with patch.dict(
            os.environ,
            SGLANG_QWEN4_PD_SIDE="regular",
            SGLANG_QWEN4_PD_ROOT="root",
            SGLANG_QWEN4_PD_VERSION="0",
        ):
            for sequence, kind in [
                (0, "timed"),
                (1, "verify"),
                (0, "unknown"),
                (-1, "verify"),
            ]:
                with self.assertRaises(RuntimeError):
                    self.rpc("pd", sequence=sequence, kind=kind, input_ids="[1,2,3]")
            self.state.pd_sequence = 0
            with self.assertRaisesRegex(RuntimeError, "verified"):
                self.rpc("pd", sequence=1, kind="timed", input_ids="[1]")
            with self.assertRaisesRegex(RuntimeError, "mix"):
                self.rpc()
            self.state.pd_sequence = 1
            self.state.pd_kind = "verify"
            with self.assertRaisesRegex(RuntimeError, "verified"):
                self.rpc("pd", sequence=2, kind="warmup", input_ids="[1]")
            self.transfer.assert_not_called()
