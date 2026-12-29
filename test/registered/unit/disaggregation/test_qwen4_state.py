"""Physical remapping of a committed Qwen4 decode prefix, without a device."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.qwen4_state import (
    export_qwen4_state,
    import_qwen4_state,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Pool:
    size = 32
    page_size = 8
    qsa_num_request_slots = 5
    qsa_compress_ratio = 4
    qsa_ring_size = 8
    full_attention_layer_id_mapping = {3: 0, 7: 1}

    def __init__(self, *, fia=False, empty=False):
        self.buffers = []

        def alloc(*shape, dtype=torch.bfloat16):
            data = torch.empty(shape, dtype=dtype)
            if empty:
                data.fill_(-1)
            else:
                # Different values for every row, layer, head and state field.
                values = torch.arange(data.numel()).view(shape)
                data.copy_((values + 17 * len(self.buffers)) % 251)
            self.buffers.append(data)
            return data

        self.full_kv_pool = SimpleNamespace()
        shape = (40, 1) if fia else (5, 8)
        self.kv = {i: (alloc(*shape, 2, 3), alloc(*shape, 2, 4)) for i in (3, 7)}
        self.compressed = {i: alloc(10, 1, 3) for i in (3, 7)}
        self.pending = {i: alloc(40, 1, 3) for i in (3, 7)}
        self.qsa_rope_position_buffer = alloc(40, 3, dtype=torch.int64)
        self.states = [
            ("conv", alloc(7, 4, 3), 0, 1),
            ("conv", alloc(7, 5, 3), 0, 1),
            ("temporal", alloc(7, 2, 3, 3, dtype=torch.float32), 0, 1),
            ("ple_short_conv", alloc(7, 2, 4), None, 5),
            ("ple_ngram", alloc(7, 3, dtype=torch.int32), None, (1 << 32) - 1),
        ]
        self.mamba_pool = SimpleNamespace(
            size=6,
            replayssm_write_pos=None,
            _iter_transfer_state_entries=lambda: iter(self.states),
        )

    def get_kv_buffer(self, layer):
        return self.kv[layer]

    def get_qsa_key_state_buffer(self, layer):
        return self.pending[layer]

    def get_qsa_compressed_k_buffer(self, layer):
        return self.compressed[layer]


class TestQwen4State(unittest.TestCase):
    def test_relocate_nonadjacent_pages_and_distinct_state_slots(self):
        src = _Pool()
        dst = _Pool(fia=True, empty=True)
        src_ids = [*range(24, 32), *range(8, 15)]
        dst_ids = [*range(16, 24), *range(32, 39)]
        state = export_qwen4_state(
            src,
            torch.tensor(src_ids, dtype=torch.int32),
            1,
            torch.tensor([6]),
            device="cpu",
        )
        self.assertTrue(all(t.numel() and t.is_contiguous() for t in state.values()))
        import_qwen4_state(dst, dst_ids, torch.tensor(3), 2, state)

        def check_rows(source, target, from_rows, to_rows):
            expected = torch.full_like(target, -1)
            expected[to_rows] = source[from_rows]
            self.assertTrue(torch.equal(target, expected))

        for layer in (3, 7):
            for k_or_v, other in zip(src.kv[layer], dst.kv[layer]):
                check_rows(k_or_v.flatten(0, 1), other.flatten(0, 1), src_ids, dst_ids)
            check_rows(
                src.compressed[layer], dst.compressed[layer], [6, 7, 2], [4, 5, 8]
            )
            # Positions 12..14 wrap to 4..6, relative to the *request* slot.
            check_rows(
                src.pending[layer], dst.pending[layer], [12, 13, 14], [28, 29, 30]
            )
        check_rows(
            src.qsa_rope_position_buffer,
            dst.qsa_rope_position_buffer,
            [12, 13, 14],
            [28, 29, 30],
        )
        for (_, buf, _, _), (_, other, _, _) in zip(src.states, dst.states):
            check_rows(buf, other, [6], [2])

        for buf in src.buffers:
            buf.zero_()
        restored = export_qwen4_state(dst, dst_ids, 3, 2)
        self.assertEqual(state.keys(), restored.keys())
        for key in state:
            self.assertTrue(torch.equal(state[key], restored[key]), key)

    def test_block_boundaries(self):
        for length in (1, 3, 4, 5, 8, 9):
            with self.subTest(length=length):
                src, dst = _Pool(fia=True), _Pool(empty=True)
                state = export_qwen4_state(src, list(range(8, 8 + length)), 3, 1)
                self.assertEqual("qsa.pending_rope" in state, bool(length % 4))
                self.assertEqual("qsa.compressed_k.7" in state, length >= 4)
                ids = list(range(16, 16 + length))
                import_qwen4_state(dst, ids, 1, 3, state)
                restored = export_qwen4_state(dst, ids, 1, 3)
                for name, value in state.items():
                    self.assertTrue(torch.equal(value, restored[name]), name)

    def test_bad_payload_cannot_partially_overwrite_destination(self):
        ids = [8, 9, 10, 11, 12]
        state = export_qwen4_state(_Pool(), ids, 2, 1)
        dst = _Pool(empty=True)
        last = next(reversed(state))
        for bad in (
            {k: v for k, v in state.items() if k != last},
            dict(state, unexpected=torch.ones(1)),
            dict(state, _layout=state["_layout"] + 1),
            {**state, last: state[last].float()},
            {**state, last: state[last].flatten()},
        ):
            with self.assertRaises(ValueError):
                import_qwen4_state(dst, ids, 2, 1, bad)
            self.assertTrue(all((buf == -1).all() for buf in dst.buffers))

    def test_reject_invalid_addresses(self):
        pool = _Pool()
        for ids in ([], [0], [9], [40], [8, 10], [*range(8, 16), 8], [8.5], [[8]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                export_qwen4_state(pool, ids, 1, 1)
        for req, slot in ((0, 1), (5, 1), (1, 0), (1, 7), (1, [1, 2])):
            with self.subTest(req=req, slot=slot), self.assertRaises(ValueError):
                export_qwen4_state(pool, [8], req, slot)

    def test_reject_uncommitted_or_unrepresented_state(self):
        pool = _Pool()
        pool.mamba_pool.replayssm_write_pos = torch.zeros(7)
        with self.assertRaisesRegex(ValueError, "ReplaySSM"):
            export_qwen4_state(pool, [8], 1, 1)
        pool = _Pool()
        pool.full_kv_pool.shard_size = 2
        with self.assertRaisesRegex(ValueError, "unstriped"):
            export_qwen4_state(pool, [8], 1, 1)


if __name__ == "__main__":
    unittest.main()
