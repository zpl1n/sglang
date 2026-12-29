"""CPU coverage for rank pairing, byte layouts and Mooncake failure handling."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.disaggregation import qwen4_transfer as transfer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeEngine:
    def __init__(self, registry, gpu_id):
        self.session = f"test-{gpu_id}"
        registry[self.session] = self
        self.registry = registry
        self.tx, self.rx = [torch.empty(512, dtype=torch.uint8) for _ in range(2)]
        self.registrations = []
        self.writes = []
        self.rc = 0

    def batch_register_strict(self, pointers, lengths):
        assert pointers == [self.tx.data_ptr(), self.rx.data_ptr()]
        assert lengths == [self.tx.numel(), self.rx.numel()]
        self.registrations.append(pointers)

    def get_session_id(self):
        return self.session

    def batch_transfer_sync(self, session, src, dst, lengths):
        remote = self.registry[session]
        assert src == [self.tx.data_ptr()]
        assert dst == [remote.rx.data_ptr()]
        (size,) = lengths
        self.writes.append((session, size))
        if self.rc == 0:
            remote.rx[:size].copy_(self.tx[:size])
        return self.rc


class TestQwen4Transfer(unittest.TestCase):
    def setUp(self):
        self.engines = {}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

        def allocate(gpu_id):
            engine = FakeEngine(self.engines, gpu_id)
            return engine, engine.tx, engine.rx, lambda: None

        for p in (
            patch.object(transfer, "_CAPACITY", 512),
            patch.object(transfer, "_REGISTERED_BUFFERS", []),
            patch.object(transfer, "_allocate", allocate),
            patch.dict(os.environ, SGLANG_QWEN4_TRANSFER_CHECKSUM="0"),
        ):
            p.start()
            self.addCleanup(p.stop)

    def pair(self, rank=0):
        return (
            transfer.Qwen4Transfer(self.root, "regular", rank, rank),
            transfer.Qwen4Transfer(self.root, "fast", rank, rank + 2),
        )

    def test_same_rank_bidirectional_views_and_reuse(self):
        pairs = [self.pair(rank) for rank in range(2)]
        with patch.object(transfer, "_digest", side_effect=AssertionError):
            for rank, (regular, fast) in enumerate(pairs):
                for i, (src, dst) in enumerate(
                    [(regular, fast), (fast, regular), (regular, fast)]
                ):
                    state = {
                        "raw": torch.tensor([rank, 255, i], dtype=torch.uint8),
                        "kv": torch.arange(12).reshape(3, 4).bfloat16().t(),
                        "layout": torch.tensor([rank, i]),
                        "ssm": torch.tensor(-0.0),
                    }
                    meta = json.loads(json.dumps(src.send(state)))
                    self.assertFalse({"session", "ptr"} & meta.keys())
                    self.assertEqual(
                        meta["nbytes"], sum(t.nbytes for t in state.values())
                    )
                    result = dst.receive(meta)
                    self.assertEqual(result.keys(), state.keys())
                    for name, tensor in state.items():
                        view = result[name]
                        self.assertEqual(
                            (view.dtype, view.shape), (tensor.dtype, tensor.shape)
                        )
                        self.assertTrue(
                            torch.equal(
                                view.reshape(-1).view(torch.uint8),
                                tensor.reshape(-1).view(torch.uint8),
                            )
                        )
                        self.assertEqual(
                            view.untyped_storage().data_ptr(), dst._rx.data_ptr()
                        )
                self.assertEqual(
                    self.engines[f"test-{rank}"].writes,
                    [(f"test-{rank + 2}", meta["nbytes"])] * 2,
                )
        for engine in self.engines.values():
            self.assertEqual(len(engine.registrations), 1)

    def test_rank_mismatch(self):
        src, _ = self.pair(0)
        _, dst = self.pair(1)
        with self.assertRaisesRegex(ValueError, "rank mismatch"):
            dst.receive(src.send({"kv": torch.ones(1)}))

    def test_digest_detects_corruption(self):
        with patch.dict(os.environ, SGLANG_QWEN4_TRANSFER_CHECKSUM="1"):
            src, dst = self.pair()
        meta = src.send({"kv": torch.ones(2)})
        dst.receive(meta)
        dst._rx[0] ^= 1
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            dst.receive(meta)
        with self.assertRaisesRegex(RuntimeError, "quarantined"):
            src.send({"kv": torch.ones(2)})

    def test_invalid_byte_count(self):
        src, dst = self.pair()
        meta = src.send({"kv": torch.ones(2)})
        with self.assertRaisesRegex(ValueError, "byte count"):
            dst.receive(dict(meta, nbytes=4))

    def test_stale_target_instance(self):
        src, dst = self.pair()
        meta = src.send({"kv": torch.ones(2)})
        with self.assertRaisesRegex(ValueError, "instance"):
            dst.receive(dict(meta, target_instance="stale"))

    def test_invalid_layout(self):
        row = ["x", "torch.int32", [2]]
        for layout in (
            [],
            [row, row],
            [["x", "torch.int32", [-1]]],
            [["x", "bad", [2]]],
        ):
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                transfer._regions(layout)

    def test_capacity_checked_before_writing(self):
        src, _ = self.pair()
        with self.assertRaisesRegex(ValueError, "capacity"):
            src.send({"a": torch.ones(64), "b": torch.ones(65)})
        self.assertFalse(self.engines["test-0"].writes)

    def test_failed_write_quarantines_both_peers(self):
        src, dst = self.pair()
        self.engines["test-0"].rc = -1
        state = {"kv": torch.ones(2)}
        with self.assertRaisesRegex(RuntimeError, "ret=-1"):
            src.send(state)
        for lane in (src, dst):
            with self.assertRaisesRegex(RuntimeError, "quarantined"):
                lane.send(state)
        self.assertEqual(len(self.engines["test-0"].writes), 1)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_refuses_shared_directory(self):
        self.root.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "owner-only"):
            self.pair()
        self.assertFalse(self.engines)


if __name__ == "__main__":
    unittest.main()
