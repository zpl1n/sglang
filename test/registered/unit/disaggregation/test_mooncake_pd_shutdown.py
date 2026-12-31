"""CPU regression tests for final NPU PD shutdown and process-wide TE ownership."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.srt.distributed.device_communicators import mooncake_transfer_engine as mc
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMooncakePdShutdown(unittest.TestCase):
    def setUp(self):
        self.engine = mc.MooncakeTransferEngine.__new__(mc.MooncakeTransferEngine)
        self.engine.ib_device = None
        self.engine.engine = self.native = Mock()
        self.native.batch_register_memory.return_value = 0
        self.native.batch_unregister_memory.return_value = 0
        self.transport = MooncakeTransport(engine=self.engine)
        self.transport.register(key=1, ptr=16, length=8, device=0)
        self.manager = NS(
            engine=self.engine,
            transport=self.transport,
            enable_staging=False,
            _stopped=False,
            teardown=Mock(side_effect=self.drain),
        )
        self.scheduler = NS(
            server_args=NS(enable_pd_role_switch=True),
            tp_size=2,
            disable_radix_cache=True,
            disaggregation_mode=DisaggregationMode.PREFILL,
            disagg_prefill_bootstrap_queue=NS(kv_manager=self.manager),
            _pd_role_switch_in_progress=False,
            _pd_role_switch_unhealthy=False,
            _pd_registration_handoff=None,
            qwen4_handoff=None,
            weight_updater=NS(offload_tags=set(), _session=None),
            is_fully_idle=Mock(return_value=True),
            request_lists=Mock(return_value={}),
        )
        self.disagg = NS(
            disaggregation_transfer_backend="mooncake",
            encoder_only=False,
            language_only=False,
        )
        self.memory = NS(enable_hierarchical_cache=False)
        self.moe = NS(enable_elastic_expert_backup=False, elastic_ep_backend=None)
        self.enterContext(
            patch.multiple(
                role_switch,
                get_device=lambda: NS(device="npu"),
                get_parallel=lambda: NS(pp_size=1, dp_size=1),
                get_disagg=lambda: self.disagg,
            )
        )
        self.enterContext(
            patch.multiple(
                mc,
                _mooncake_transfer_engine=self.engine,
                get_disagg=lambda: self.disagg,
                get_memory=lambda: self.memory,
                get_exec=lambda: NS(moe=self.moe),
            )
        )

    def drain(self, *, preserve_registration=False):
        self.assertIs(mc.get_mooncake_transfer_engine(), self.engine)
        self.assertIs(self.engine.engine, self.native)
        self.native.batch_unregister_memory.assert_not_called()
        self.manager._stopped = True
        if preserve_registration:
            self.manager.transport = None
            return self.transport
        self.transport.close()

    def assert_retained(self):
        self.assertIs(mc.get_mooncake_transfer_engine(), self.engine)
        self.assertIs(self.engine.engine, self.native)

    def test_final_prefill_drains_before_deregister_and_releases_only_once(self):
        role_switch.shutdown_mooncake_pd(self.scheduler)
        role_switch.shutdown_mooncake_pd(self.scheduler)
        self.manager.teardown.assert_called_once_with(preserve_registration=True)
        self.native.batch_unregister_memory.assert_called_once_with([16])
        self.assertFalse(self.transport.registered_regions())
        self.assertIsNone(self.scheduler.disagg_prefill_bootstrap_queue)
        self.assertIsNone(mc.get_mooncake_transfer_engine())
        self.assertIsNone(self.engine.engine)

    def test_final_decode_releases_queues_and_engine(self):
        s = self.scheduler
        s.disaggregation_mode = DisaggregationMode.DECODE
        s.disagg_decode_prealloc_queue = NS(kv_manager=self.manager)
        s.disagg_decode_transfer_queue = object()
        with patch.object(role_switch.CommonKVReceiver, "close_all_sockets") as close:
            role_switch.shutdown_mooncake_pd(s)
        close.assert_called_once_with()
        self.assertIsNone(s.disagg_decode_prealloc_queue)
        self.assertIsNone(s.disagg_decode_transfer_queue)
        self.assertIsNone(self.engine.engine)

    def test_online_role_teardown_keeps_shared_engine(self):
        role_switch.teardown_disaggregation(self.scheduler)
        self.manager.teardown.assert_called_once_with()
        self.assert_retained()

    def test_unsafe_or_shared_shutdown_never_stops_manager(self):
        s = self.scheduler
        for obj, field, value in (
            (s, "tp_size", 4),
            (s.server_args, "enable_pd_role_switch", False),
            (s, "_pd_role_switch_in_progress", True),
            (s, "_pd_role_switch_unhealthy", True),
            (s, "_pd_registration_handoff", object()),
            (s, "qwen4_handoff", object()),
            (s.weight_updater, "offload_tags", {"weights"}),
            (s.weight_updater, "_session", object()),
            (s.is_fully_idle, "return_value", False),
            (s.request_lists, "return_value", {ListKind.PD_HELD: [object()]}),
            (self.manager, "enable_staging", True),
            (self.disagg, "encoder_only", True),
            (self.disagg, "language_only", True),
            (self.memory, "enable_hierarchical_cache", True),
            (self.moe, "enable_elastic_expert_backup", True),
            (self.moe, "elastic_ep_backend", "mooncake"),
            (self.manager, "engine", object()),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                role_switch.shutdown_mooncake_pd(s)
                self.manager.teardown.assert_not_called()
                self.assert_retained()

    def test_replaced_singleton_is_not_released(self):
        replacement = object()
        with patch.object(mc, "_mooncake_transfer_engine", replacement):
            mc.release_pd_mooncake_engine(self.engine)
            self.assertIs(mc.get_mooncake_transfer_engine(), replacement)
            self.assertIs(self.engine.engine, self.native)

    def test_drain_failure_keeps_registrations_and_engine(self):
        self.manager.teardown.side_effect = RuntimeError("transfer still active")
        with self.assertRaisesRegex(RuntimeError, "transfer still active"):
            role_switch.shutdown_mooncake_pd(self.scheduler)
        self.native.batch_unregister_memory.assert_not_called()
        self.assert_retained()

    def test_failed_deregistration_retains_engine(self):
        self.native.batch_unregister_memory.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            role_switch.shutdown_mooncake_pd(self.scheduler)
        self.assertTrue(self.transport.registered_regions())
        self.assert_retained()


if __name__ == "__main__":
    unittest.main()
