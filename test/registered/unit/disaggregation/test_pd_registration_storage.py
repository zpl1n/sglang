"""Check registrations against the current static KV and state allocations."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import static_kv_storage as storage
from sglang.srt.mem_cache.kv.decl import Region
from sglang.srt.mem_cache.kv.plan import WireEntry
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _region(ptr, stride=8):
    return Region(ptrs=(ptr,), lens=(1024,), item_lens=(stride,))


class TestPDRegistrationStorage(unittest.TestCase):
    def setUp(self):
        self.pool = SimpleNamespace(kv=_region(32))
        self.state = SimpleNamespace(region=_region(64), kind="qsa_pending")
        allocator = SimpleNamespace(
            get_kvcache=lambda: self.pool, state=SimpleNamespace(pool=self.state)
        )
        self.storage = storage.StaticKVStorage(object(), allocator)

        def states(pool, *, state_pool, draft_token_to_kv_pool, total_kv_layers):
            return storage._StaticStateEntries(
                owner_view=pool,
                regions={"state0": state_pool.region},
                views={"state0": lambda: state_pool},
                wire_entries=(
                    WireEntry(sub_pool="state0", part="", state_type=state_pool.kind),
                ),
            )

        for name, reader in (
            ("_static_owner_region", lambda pool: pool.kv),
            ("_static_state_entries", states),
        ):
            patcher = patch.object(storage, name, reader)
            patcher.start()
            self.addCleanup(patcher.stop)

    def cache(self):
        self.storage.regions(self.storage.owner)
        self.storage.wire_entries()

    def test_equal_regions_with_fresh_view_callbacks(self):
        self.cache()
        self.pool.kv = _region(32)
        self.state.region = _region(64)
        self.storage.validate_pd_registration()

    def test_uncached_registration_is_not_inferred(self):
        with self.assertRaisesRegex(RuntimeError, "Missing static PD"):
            self.storage.validate_pd_registration()

    def test_replaced_kv_does_not_update_cached_descriptor(self):
        self.cache()
        self.pool.kv = _region(96)
        with self.assertRaisesRegex(RuntimeError, "KV region changed"):
            self.storage.validate_pd_registration()
        self.assertEqual(self.storage.regions(self.storage.owner), _region(32))

    def test_state_address_or_layout_changes_do_not_refresh_cache(self):
        self.cache()
        for changed in (_region(96), _region(64, stride=16)):
            with self.subTest(region=changed):
                self.state.region = changed
                with self.assertRaisesRegex(RuntimeError, "state registration changed"):
                    self.storage.validate_pd_registration()
                self.assertEqual(self.storage.regions("state0"), _region(64))

    def test_wire_semantics_can_change_at_the_same_address(self):
        self.cache()
        self.state.kind = "qsa_compressed"
        with self.assertRaisesRegex(RuntimeError, "state registration changed"):
            self.storage.validate_pd_registration()


if __name__ == "__main__":
    unittest.main()
