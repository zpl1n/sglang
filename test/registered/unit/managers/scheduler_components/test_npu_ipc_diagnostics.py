"""CPU checks of the opt-in NPU handoff diagnostics."""

import os
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.weight_sync import npu_ipc_diagnostics as diag
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNpuIpcDiagnostics(unittest.TestCase):
    def setUp(self):
        def start(patcher):
            self.addCleanup(patcher.stop)
            return patcher.start()

        start(
            patch.dict(
                os.environ, SGLANG_NPU_TP_DIAGNOSTICS="0", SGLANG_NPU_IPC_SYNC="0"
            )
        )
        self.group = SimpleNamespace(
            device=SimpleNamespace(type="npu"),
            rank_in_group=1,
            world_size=2,
            cpu_group=object(),
            all_reduce=Mock(side_effect=lambda tensor: tensor * 2),
        )
        self.context = start(
            patch.object(diag, "_tp_context", return_value=(self.group, False))
        )
        self.npu = start(patch.object(torch, "npu", create=True))
        ones = torch.ones
        self.allocate = start(
            patch.object(
                torch, "ones", side_effect=lambda n, dtype, device: ones(n, dtype=dtype)
            )
        )
        self.vote = start(
            patch.object(
                torch.distributed, "all_gather_object", side_effect=self._gather
            )
        )
        self.trace = start(patch("builtins.print"))

    def _gather(self, results, failed, group):
        self.assertIs(group, self.group.cpu_group)
        results[:] = [False, failed]

    def test_disabled_or_non_npu(self):
        diag.probe_npu_tp("before_release")
        with diag.keep_npu_ipc_tensors([]):
            pass
        self.context.assert_not_called()
        os.environ.update(SGLANG_NPU_TP_DIAGNOSTICS="1", SGLANG_NPU_IPC_SYNC="1")
        self.group.device = torch.device("cpu")
        diag.probe_npu_tp("before_release")
        with diag.keep_npu_ipc_tensors([]):
            pass
        self.npu.synchronize.assert_not_called()
        self.group.all_reduce.assert_not_called()
        self.vote.assert_not_called()

    def test_probe_nonleader_uses_both_bf16_sizes(self):
        os.environ.update(SGLANG_NPU_TP_DIAGNOSTICS="1", HCCL_OP_EXPANSION_MODE="AIV")
        with diag.keep_npu_ipc_tensors([]):
            pass
        self.npu.synchronize.assert_not_called()
        diag.probe_npu_tp("after_release")
        data = [call.args[0] for call in self.group.all_reduce.call_args_list]
        self.assertEqual([t.nbytes for t in data], [1024, 2 << 20])
        self.assertTrue(all(t.dtype == torch.bfloat16 for t in data))
        self.assertEqual(self.npu.synchronize.call_count, 4)
        last = self.trace.call_args.args[0]
        self.assertIn("phase=after_release rank=1 world=2", last)
        self.assertIn("HCCL_OP_EXPANSION_MODE=AIV", last)
        self.assertIn("bytes=2097152 status=ok", last)

    def test_reject_partial_control_before_collective(self):
        os.environ["SGLANG_NPU_TP_DIAGNOSTICS"] = "1"
        self.context.return_value = self.group, True
        with self.assertRaisesRegex(RuntimeError, "full TP"):
            diag.probe_npu_tp("after_weights_resume")
        self.vote.assert_not_called()
        self.group.all_reduce.assert_not_called()

    def test_bad_sum_fails_before_second_size(self):
        os.environ["SGLANG_NPU_TP_DIAGNOSTICS"] = "1"
        self.group.all_reduce.side_effect = lambda tensor: tensor
        with self.assertRaisesRegex(
            RuntimeError, r"phase=end_weight_update.*bytes=1024 stage=all_reduce"
        ) as caught:
            diag.probe_npu_tp("end_weight_update")
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.group.all_reduce.assert_called_once()

    def test_remote_error_prevents_hccl(self):
        os.environ["SGLANG_NPU_TP_DIAGNOSTICS"] = "1"

        def remote_failure(results, failed, group):
            results[:] = [True, False]

        self.vote.side_effect = remote_failure
        with self.assertRaisesRegex(RuntimeError, r"stage=prepare failed_ranks=\[0\]"):
            diag.probe_npu_tp("before_kv_register")
        self.group.all_reduce.assert_not_called()

    def test_ipc_sync_holds_storage_even_if_loader_consumes_input(self):
        os.environ["SGLANG_NPU_IPC_SYNC"] = "1"
        diag.probe_npu_tp("after_kv_register")
        self.context.assert_not_called()
        for flattened in (False, True):
            with self.subTest(flattened=flattened):
                data = torch.empty(1)
                ref = weakref.ref(data)
                payload = {"flattened_tensor": data} if flattened else [("w", data)]
                del data
                self.npu.synchronize.reset_mock()
                self.npu.synchronize.side_effect = lambda device: self.assertIsNotNone(
                    ref()
                )
                with diag.keep_npu_ipc_tensors(payload):
                    payload.clear()
                    self.npu.synchronize.assert_not_called()
                self.npu.synchronize.assert_called_once_with(self.group.device)
                self.assertIsNone(ref())

    def test_ipc_synchronizes_on_loader_error_and_propagates_device_failure(self):
        os.environ["SGLANG_NPU_IPC_SYNC"] = "1"
        with self.assertRaisesRegex(ValueError, "loader failed"):
            with diag.keep_npu_ipc_tensors([]):
                raise ValueError("loader failed")
        self.npu.synchronize.assert_called_once()
        self.npu.synchronize.side_effect = RuntimeError("device failed")
        with self.assertRaisesRegex(
            RuntimeError, "phase=before_release rank=1"
        ) as caught:
            with diag.keep_npu_ipc_tensors([]):
                pass
        self.assertEqual(str(caught.exception.__cause__), "device failed")


if __name__ == "__main__":
    unittest.main()
