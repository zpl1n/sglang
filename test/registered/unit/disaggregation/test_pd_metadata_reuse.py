"""Exercise PD AUX lifetime and role-local admission limits on CPU."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestPDMetadataReuse(unittest.TestCase):
    def setUp(self):
        self.s = SimpleNamespace(
            _pd_reuse_enabled=True,
            _pd_resident_metadata=None,
            tp_size=2,
            draft_worker=None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            enable_hisparse=False,
            disaggregation_mode=DisaggregationMode.PREFILL,
            max_running_requests=4,
            req_to_token_pool=SimpleNamespace(size=8),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen4_exp", architectures=[])
            ),
        )
        device = patch.object(utils, "metadata_buffer_device", return_value="cpu")
        device.start()
        self.addCleanup(device.stop)

    def init(self, mode, **extra):
        self.s.disaggregation_mode = mode
        scheduler.Scheduler._init_disaggregation_metadata(
            self.s,
            hidden_size=16,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=32,
            **extra,
        )
        return self.s.disagg_metadata_buffers

    def test_opt_in_only_for_supported_servers(self):
        parallel = SimpleNamespace(pp_size=1, dp_size=1)
        device = SimpleNamespace(device="npu")
        disagg = SimpleNamespace(
            enable_pd_role_switch=True, disaggregation_transfer_backend="mooncake"
        )
        enabled = scheduler.Scheduler._can_reuse_pd_registrations
        with (
            patch.dict(os.environ, SGLANG_PD_MOONCAKE_REUSE="1"),
            patch.object(scheduler, "get_parallel", return_value=parallel),
            patch.object(scheduler, "get_device", return_value=device),
            patch.object(scheduler, "get_disagg", return_value=disagg),
            envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
        ):
            self.assertTrue(enabled(self.s))
            with envs.SGLANG_DISAGG_STAGING_BUFFER.override(True):
                self.assertFalse(enabled(self.s))
            for obj, key, unsupported in (
                (disagg, "enable_pd_role_switch", False),
                (disagg, "disaggregation_transfer_backend", "nixl"),
                (device, "device", "cuda"),
                (parallel, "pp_size", 2),
                (parallel, "dp_size", 2),
                (self.s, "tp_size", 4),
                (self.s, "disaggregation_mode", DisaggregationMode.NULL),
                (self.s, "draft_worker", object()),
                (self.s, "enable_hisparse", True),
                (self.s.spec_algorithm, "is_none", lambda: False),
                (self.s.model_config.hf_config, "model_type", "other"),
            ):
                with self.subTest(key=key), patch.object(obj, key, unsupported):
                    self.assertFalse(enabled(self.s))
            del os.environ["SGLANG_PD_MOONCAKE_REUSE"]
            self.assertFalse(enabled(self.s))

    def test_role_switch_preserves_storage_and_resets_all_fields(self):
        with (
            envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(256),
            envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(True),
        ):
            original = None
            for role, rows in (
                (DisaggregationMode.PREFILL, 8),
                (DisaggregationMode.DECODE, 16),
                (DisaggregationMode.PREFILL, 8),
            ):
                active = self.init(
                    role, output_dsa_topk_indices_dim=32, kv_checksum_enabled=True
                )
                alloc = self.s.req_to_metadata_buffer_idx_allocator
                self.assertEqual(
                    [alloc.alloc() for _ in range(rows)], list(range(rows))
                )
                self.assertIsNone(alloc.alloc())
                self.assertEqual(active.output_ids.size(0), 16)
                if original is None:
                    original = active.get_buf_infos()
                self.assertEqual(active.get_buf_infos(), original)
                self.assertIs(active, self.s._pd_resident_metadata)
                self.assertEqual(len(active.get_buf_tensors()), 17)
                for buf in active.get_buf_tensors():
                    sentinel = -1 if buf is active.output_dsa_topk_indices else 0
                    self.assertTrue(torch.equal(buf, torch.full_like(buf, sentinel)))
                    buf.fill_(7)
                self.s.disagg_metadata_buffers = None
                self.s.req_to_metadata_buffer_idx_allocator = None

    def test_wait_for_reset_before_publishing_buffers(self):
        buffers = self.init(DisaggregationMode.DECODE)
        buffers.bootstrap_room.fill_(8)
        buffers.on_device = True
        self.s.disagg_metadata_buffers = None

        def verify_ready(device):
            self.assertIsNone(self.s.disagg_metadata_buffers)
            self.assertEqual(device, buffers.output_ids.device)
            self.assertEqual(int(buffers.bootstrap_room[0, 0].item()), 0)

        with patch.object(torch, "get_device_module") as get_module:
            get_module.return_value.synchronize.side_effect = verify_ready
            self.assertIs(self.init(DisaggregationMode.PREFILL), buffers)
            get_module.return_value.synchronize.assert_called_once()

    def test_changed_layout_is_rejected_before_reset(self):
        buffers = self.init(DisaggregationMode.DECODE)
        buffers.output_ids.fill_(7)
        with self.assertRaisesRegex(RuntimeError, "layout changed"):
            self.init(DisaggregationMode.PREFILL, max_top_logprobs_num=64)
        self.s.req_to_token_pool.size += 1
        with self.assertRaisesRegex(RuntimeError, "layout changed"):
            self.init(DisaggregationMode.PREFILL)
        self.assertEqual(buffers.output_ids[0, 0].item(), 7)

    def test_disabled_retains_independent_sizes(self):
        self.s._pd_reuse_enabled = False
        p = self.init(DisaggregationMode.PREFILL)
        d = self.init(DisaggregationMode.DECODE)
        self.assertEqual((p.output_ids.size(0), d.output_ids.size(0)), (8, 16))
        self.assertIsNone(self.s._pd_resident_metadata)
        self.s.model_config.hf_config.architectures = ["MiniMaxM3SparseForCausalLM"]
        self.assertEqual(self.init(DisaggregationMode.DECODE).output_ids.size(0), 64)


if __name__ == "__main__":
    unittest.main()
