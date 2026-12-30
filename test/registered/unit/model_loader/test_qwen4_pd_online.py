"""Exercise the online controller on a non-leader CPU mock."""

import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.weight_sync import qwen4_inplace as switch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _request(rid="a", ids=(1, 2), budget=4):
    return dict(rid=rid, ids=ids, budget=budget)


class _Plan:
    validated = True
    next_tp = 4

    def run(self, source_tp, verify):
        if source_tp != self.next_tp:
            raise RuntimeError("wrong source")
        self.next_tp = 8 // source_tp
        return dict(source_tp=source_tp, verify=verify)


class TestOnlinePD(unittest.TestCase):
    def setUp(self):
        model = type("Qwen4ExpForConditionalGeneration", (), {})()
        model.quant_config = None
        model.config = SimpleNamespace(vocab_size=256)
        runner = SimpleNamespace(model=model, dtype=torch.bfloat16, device="npu")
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
            tp_rank=1,
            pp_size=1,
            attn_dcp_size=1,
            attn_tp_size=4,
            moe_tp_size=4,
            num_dp_ranks=1,
        )
        self.state = switch.InplaceTP(
            pd_sequence=4,
            pd_kind="warmup",
            binding=SimpleNamespace(activate=nullcontext, rank=0, replica=1),
            tp2=SimpleNamespace(runner=object(), model=model),
            storage=((), ()),
            transport=SimpleNamespace(),
            strided=_Plan(),
        )
        self.forward = Mock(
            side_effect=lambda *a, **kw: dict(
                role="prefill" if kw["prefill"] else "decode"
            )
        )
        module = SimpleNamespace(make_transport=None, run_pd=self.forward)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        for cm in (
            patch.dict(
                os.environ,
                SGLANG_QWEN4_INPLACE_TP="1",
                SGLANG_QWEN4_PD_SIDE="regular",
                SGLANG_QWEN4_PD_ROOT=root.name,
                SGLANG_QWEN4_PD_VERSION="0",
            ),
            patch.dict(
                sys.modules, {"sglang.srt.weight_sync.qwen4_pd_forward": module}
            ),
            patch.object(switch, "_sync"),
            patch.object(switch, "_storage", return_value=()),
        ):
            cm.start()
            self.addCleanup(cm.stop)

    def rpc(self, seq, tp, *requests, gather=lambda x: [x] * 4):
        params = dict(
            action="pd_online",
            sequence=seq,
            target_tp=tp,
            requests=json.dumps(requests),
        )
        return self.state.run(self.manager, self.parallel, params, gather)

    def verify(self, seq):
        params = dict(action="pd", kind="verify", sequence=seq, input_ids="[1]")
        return self.state.run(self.manager, self.parallel, params, lambda x: [x] * 4)

    def test_dispatch_switch_idle_and_final_verify(self):
        row = self.rpc(0, 4, _request())
        self.assertEqual((row["sequence"], row["tp"], row["transfer"]), (0, 4, []))
        self.assertEqual(row["pd"][0]["result"], {"rid": "a", "role": "prefill"})
        self.assertGreater(self.forward.call_args.kwargs["sequence"], 6)
        row = self.rpc(1, 2)
        self.assertEqual(row["pd"], [])
        self.assertEqual(row["transfer"][0]["result"], dict(source_tp=4, verify=False))
        self.assertEqual(
            self.rpc(2, 2, _request())["pd"][0]["result"], dict(role="idle")
        )
        self.forward.assert_called_once()
        req = _request("b", [8, 9], 11)
        row = self.rpc(3, 2, _request(), req)
        self.assertEqual(row["pd"][0]["result"], {"role": "prefill", "rid": "b"})
        self.assertEqual(row["transfer"], [])
        self.assertEqual(self.forward.call_args.args[1], req["ids"])
        self.assertEqual(self.forward.call_args.kwargs["budget"], 11)
        with self.assertRaisesRegex(RuntimeError, "Restore TP4"):
            self.verify(5)
        self.assertEqual(self.rpc(4, 4)["transfer"][0]["result"]["source_tp"], 2)
        for seq in (5, 6):
            self.assertTrue(self.verify(seq)["transfer"][0]["result"]["verify"])
        with self.assertRaisesRegex(RuntimeError, "ordered"):
            self.rpc(5, 4, _request())

    def test_reject_invalid_commands_before_mutation(self):
        for args in [
            (0, 4),
            (0, 2, _request()),
            (0, 4, _request(), _request("b")),
            (1, 4, _request()),
            (False, 4, _request()),
            (0, 4.0, _request()),
            (0, 8),
            (0, 4, {}),
            (0, 4, _request("")),
            (0, 4, _request("a\n")),
            (0, 4, _request(ids=[256])),
            (0, 4, _request(ids=[False])),
            (0, 4, _request(ids=[0] * 1025)),
            (0, 4, _request(budget=1)),
            (0, 4, _request(budget=17)),
            (0, 4, _request(budget=4.0)),
        ]:
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                self.rpc(*args)
        self.assertEqual(self.state.online_sequence, -1)
        self.manager.flush_cache.assert_not_called()
        self.rpc(0, 2)
        with self.assertRaisesRegex(RuntimeError, "distinct"):
            self.rpc(1, 2, _request(), _request())
        with self.assertRaisesRegex(RuntimeError, "ordered"):
            self.rpc(0, 2, _request())
        self.forward.assert_not_called()

    def test_require_warmup_and_unanimous_dispatch(self):
        self.state.strided.validated = False
        with self.assertRaisesRegex(RuntimeError, "verified"):
            self.rpc(0, 2)
        self.state.strided.validated = True
        self.state.pd_kind = "verify"
        with self.assertRaisesRegex(RuntimeError, "warmed"):
            self.rpc(0, 2)
        self.state.pd_kind = "warmup"
        with self.assertRaisesRegex(RuntimeError, "Inconsistent"):
            self.rpc(
                0, 4, _request(), gather=lambda x: [x] * 3 + [dict(x, result="wrong")]
            )
        self.manager.flush_cache.assert_not_called()

    def test_forwards_fail_closed(self):
        self.forward.side_effect = ValueError("forward failed")
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            self.rpc(0, 4, _request())
        with self.assertRaisesRegex(RuntimeError, "Discard"):
            self.rpc(0, 2)
