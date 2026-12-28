"""Check whole-batch ownership and failure semantics without accelerator hardware."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import switch_profile
from sglang.srt.disaggregation.mooncake import registration_reuse as reuse
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport, Registration
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestRegistrationReuse(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.get_session_id.return_value = "local"
        self.engine.batch_deregister.return_value = 0
        self.tensor = NS(device="npu:0", stride=lambda: (8, 1), dtype="int64")
        self.meta = NS(
            get_buf_tensors=lambda: [self.tensor],
            get_buf_infos=lambda: ([32], [8], [8]),
        )
        region = NS(ptrs=(16, 0), lens=(16, 0), item_lens=(4, 0))
        self.storage = NS(
            owner="kv",
            regions=lambda *a, **kw: region,
            wire_entries=lambda: [NS(sub_pool="state", part=None)],
        )
        self.pool = object()
        self.scheduler = NS()
        votes = patch.object(
            reuse, "_vote", side_effect=lambda reason, **kwargs: reason
        )
        self.vote = votes.start()
        self.addCleanup(votes.stop)
        self.original = self.manager()
        self.profile = switch_profile._Profile()
        token = switch_profile._active.set(self.profile)
        self.addCleanup(switch_profile._active.reset, token)

    def manager(self, **kwargs):
        args = NS(
            gpu_id=0,
            _pd_reuse_buffers=(self.storage, self.pool, self.meta),
            _pd_registration_handoff=getattr(
                self.scheduler, "_pd_registration_handoff", None
            ),
            kv_data_ptrs=[16, 0],
            kv_data_lens=[16, 0],
            kv_item_lens=[4, 0],
            aux_data_ptrs=[32],
            aux_data_lens=[8],
            aux_item_lens=[8],
            state_types=["MAMBA"],
            state_data_ptrs=[[16, 0]],
            state_data_lens=[[16, 0]],
            state_item_lens=[[4, 0]],
        )
        vars(args).update(kwargs)
        manager = NS(
            kv_args=args,
            engine=self.engine,
            transport=MooncakeTransport(engine=self.engine),
        )
        manager._kv_args_registrations = lambda: [
            Registration(key=key, ptr=ptr, length=length, device=0)
            for key, ptr, length in zip(range(5), (16, 0, 32, 16, 0), (16, 0, 8, 16, 0))
        ]

        def detach(*, preserve_registration):
            self.assertTrue(preserve_registration)
            transport, manager.transport = manager.transport, None
            return transport

        manager.teardown = detach
        self.assertTrue(reuse.defer_registration(manager))
        return manager

    def switch(self, source, **kwargs):
        with reuse.registration_handoff(self.scheduler) as pending:
            with pending.drain():
                pending.detach(source)
            target = self.manager(**kwargs)
            self.assertFalse(target.transport.registered_regions())
        return target

    def test_six_switches_and_train(self):
        source = self.original
        transport = source.transport
        for _ in range(6):
            target = self.switch(source)
            self.assertIsNone(source.transport)
            self.assertIs(target.transport, transport)
            source = target
        self.engine.batch_register_strict.assert_called_once_with([16, 32], [16, 8])
        self.engine.batch_deregister.assert_not_called()
        self.assertEqual(self.profile.counters["reuse_regions"], 12)
        self.assertEqual(self.profile.counters["reuse_bytes"], 144)
        self.assertEqual(self.profile.counters["registration_reused"], 6)
        self.assertNotIn("engine.batch_register", self.profile.functions)
        self.assertNotIn("engine.batch_deregister", self.profile.functions)
        previous = transport.registration_lease
        transport.close()
        self.assertIsNone(transport.registration_lease)
        self.assertTrue(reuse.defer_registration(source))
        self.assertIsNot(transport.registration_lease, previous)
        self.assertEqual(self.engine.batch_register_strict.call_count, 2)

    def test_same_address_different_owner_replaces_entire_batch(self):
        self.pool = object()
        target = self.switch(self.original)
        self.engine.batch_deregister.assert_called_once()
        self.assertEqual(set(self.engine.batch_deregister.call_args.args[0]), {16, 32})
        self.assertEqual(self.engine.batch_register_strict.call_count, 2)
        self.assertIsNotNone(target.transport.registration_lease)
        self.assertEqual(self.profile.counters["reuse_fallback_owners"], 1)

    def test_layout_change_falls_back(self):
        self.switch(self.original, state_types=["QSA"])
        self.assertEqual(self.profile.counters["reuse_fallback_layout"], 1)

    def test_peer_miss_cold_registers_locally(self):
        self.vote.side_effect = [None, None, None, "owners", None]
        self.switch(self.original)
        self.assertEqual(self.engine.batch_register_strict.call_count, 2)

    def test_rejected_deregistration_keeps_lease_and_does_not_register(self):
        self.engine.batch_deregister.return_value = -1
        old = self.original.transport
        self.pool = object()
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            self.switch(self.original)
        self.assertIsNotNone(old.registration_lease)
        self.assertTrue(old.registered_regions())
        self.assertIs(self.scheduler._pd_registration_handoff.transport, old)
        self.engine.batch_register_strict.assert_called_once()

    def test_register_failure_does_not_publish_regions(self):
        self.engine.batch_register_strict.side_effect = RuntimeError("overlap")
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            self.switch(self.original, kv_layout="different")
        pending = self.scheduler._pd_registration_handoff
        self.assertIsNone(pending.target.transport.registration_lease)
        self.assertFalse(pending.target.transport.registered_regions())

    def test_invalid_source_or_unloaded_pool_is_never_reused(self):
        self.original.transport.close()
        with self.assertRaisesRegex(RuntimeError, "no longer"):
            self.switch(self.original)

    def test_truncated_key_list_rejected_before_registration(self):
        with self.assertRaisesRegex(RuntimeError, "inconsistent KV"):
            self.switch(self.original, kv_item_lens=[4])
        self.engine.batch_deregister.assert_not_called()

    def test_peer_drain_failure_prevents_rebuild(self):
        self.vote.side_effect = ["failed", "failed"]
        with self.assertRaisesRegex(RuntimeError, "peer failure"):
            self.switch(self.original)
        self.assertIsNone(self.scheduler._pd_registration_handoff.target)

    def test_live_validation_precedes_teardown(self):
        self.storage.validate_pd_registration = Mock(
            side_effect=RuntimeError("stale state")
        )
        with self.assertRaisesRegex(RuntimeError, "stale state"):
            self.switch(self.original)
        self.assertIsNotNone(self.original.transport)

    def test_not_opted_in(self):
        self.assertFalse(reuse.defer_registration(NS(kv_args=NS())))
