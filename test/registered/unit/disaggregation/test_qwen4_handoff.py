"""CPU checks for Qwen4 handoff manifests, claims and decode-only acknowledgments."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation import qwen4_handoff as handoff
from sglang.srt.disaggregation import qwen4_state
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

KEY = "1" * 32
VERSION = "weights-7"


class FinishLength:
    pass


def _request(op, key=KEY):
    item = {"op": op, "version": VERSION, "id": key}
    exporting = op == "export"
    return SimpleNamespace(
        rid="source" if exporting else "target",
        origin_input_ids=[3, 5] if exporting else [3, 5, 7, 11],
        output_ids=[7, 11] if exporting else [],
        sampling_params=SimpleNamespace(
            custom_params={handoff.KEY: item},
            max_new_tokens=2,
        ),
        kv=SimpleNamespace(holds_kv=True, kv_committed_len=3, req_pool_idx=1),
        finished_reason=FinishLength(),
    )


def _record(controller, req, decode=True):
    mode = SimpleNamespace(is_decode=lambda: decode)
    controller.record(SimpleNamespace(reqs=[req], forward_mode=mode))


class TestQwen4Handoff(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.root.chmod(0o700)
        self.version = Mock(return_value=VERSION)
        self.import_state = Mock()
        for p in (
            patch.object(handoff, "_version", self.version),
            patch.object(
                qwen4_state, "export_qwen4_state", return_value={"kv": torch.ones(3)}
            ),
            patch.object(qwen4_state, "import_qwen4_state", self.import_state),
            patch.object(
                torch, "npu", SimpleNamespace(synchronize=Mock()), create=True
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.managers.req": SimpleNamespace(
                        FINISH_LENGTH=FinishLength
                    )
                },
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

        scheduler = Mock()
        scheduler.req_to_token_pool.req_index_to_mamba_index_mapping = torch.tensor(
            [0, 9]
        )
        scheduler.req_to_token_pool.req_to_token = torch.arange(8).reshape(2, 4)
        scheduler.token_to_kv_pool_allocator.state_ids.return_value.ids.return_value = 9
        self.src = []
        self.dst = []
        for rank in range(2):
            tx = Mock()
            tx.send.return_value = dict(
                nbytes=12, transfer_ms=1.0, rank=rank, sha256="a" * 64
            )
            rx = Mock()
            rx.receive.return_value = {"kv": torch.ones(3)}
            self.src.append(handoff.Handoff(scheduler, self.root, "regular", rank, tx))
            self.dst.append(handoff.Handoff(scheduler, self.root, "fast", rank, rx))

    def _export(self):
        for controller in self.src:
            controller.release(_request("export"))

    def _restore(self, rank=0, req=None):
        if req is None:
            req = _request("resume")
        self.dst[rank]._restore(
            req, handoff._item(req), object(), torch.tensor([13, 8, 4]), 2, 3
        )
        return req

    def _finish(self, rank, *, decode_steps=2, prefill=False):
        req = self._restore(rank)
        if prefill:
            _record(self.dst[rank], req, decode=False)
        req.output_ids = [13, 17]
        for _ in range(decode_steps):
            _record(self.dst[rank], req)
        self.dst[rank].release(req)

    def test_two_rank_ack_required_before_next_export(self):
        self._export()
        self._finish(0)
        ack = json.loads((self.root / f"{KEY}.0.ack.json").read_text())
        self.assertEqual(ack["committed_tokens"], 3)
        self.assertEqual(ack["source_rid"], "source")
        self.assertEqual(ack["target_rid"], "target")
        self.assertEqual((ack["prefill_steps"], ack["decode_steps"]), (0, 2))
        self.assertFalse((self.root / f"{KEY}.1.ack.json").exists())
        next_req = _request("export", "2" * 32)
        for controller in self.src:
            with self.assertRaises(RuntimeError):
                controller._export(next_req, handoff._item(next_req))
            controller.transport.send.assert_called_once()
        self._finish(1)
        for rank, controller in enumerate(self.src):
            controller._export(next_req, handoff._item(next_req))
            self.assertEqual(controller.transport.send.call_count, 2)
            meta = self.dst[rank].transport.receive.call_args.args[0]
            self.assertEqual(meta["rank"], rank)
        self.assertEqual(self.import_state.call_count, 2)

    def test_mismatched_ack_cannot_release_staging(self):
        self._export()
        for rank in range(2):
            self._finish(rank)
        path = self.root / f"{KEY}.1.ack.json"
        original = json.loads(path.read_text())
        req = _request("export", "2" * 32)
        for field, value in (
            ("id", "3" * 32),
            ("source_rid", "other-source"),
            ("target_rid", "other-target"),
            ("version", "weights-6"),
        ):
            with self.subTest(field=field):
                path.write_text(json.dumps({**original, field: value}))
                with self.assertRaises((ValueError, RuntimeError)):
                    self.src[0]._export(req, handoff._item(req))
                self.src[0].transport.send.assert_called_once()

    def test_invalid_request_metadata_never_reaches_scheduler(self):
        options = dict(enabled=True, standalone=True, budget=2, version=VERSION)
        with patch("sglang.srt.sampling.qwen4_replay.validate_greedy"):
            params = _request("resume").sampling_params
            handoff.validate_handoff(params, **options)
            for field, value in (
                ("id", "../prefix"),
                ("op", "overwrite"),
                ("version", "weights-6"),
                ("ptr", 12345),
            ):
                with self.subTest(field=field):
                    params = _request("resume").sampling_params
                    params.custom_params[handoff.KEY][field] = value
                    with self.assertRaises(ValueError):
                        handoff.validate_handoff(params, **options)

    def test_duplicate_claim_and_export_never_replay(self):
        self._export()
        for rank in range(2):
            self._finish(rank)
            with self.assertRaises((FileExistsError, ValueError)):
                self._restore(rank)
            self.dst[rank].transport.receive.assert_called_once()
        for controller in self.src:
            duplicate = _request("export")
            with self.assertRaises(ValueError):
                controller._export(duplicate, handoff._item(duplicate))
            controller.transport.send.assert_called_once()

    def test_checks_both_rank_manifests_before_claim(self):
        self._export()
        for rank in range(2):
            path = self.root / f"{KEY}.{rank}.ready.json"
            original = json.loads(path.read_text())
            for field, value in (
                ("id", "0" * 32),
                ("source", "fast"),
                ("source_rid", "wrong-request"),
                ("rank", 1 - rank),
                ("version", "weights-6"),
                ("prefix_sha256", "0" * 64),
                ("committed_tokens", 4),
            ):
                with self.subTest(rank=rank, field=field):
                    path.write_text(json.dumps({**original, field: value}))
                    with self.assertRaises(ValueError):
                        self._restore()
                    self.assertFalse((self.root / f"{KEY}.0.claim.json").exists())
            path.write_text(json.dumps(original))
        self.dst[0].transport.receive.assert_not_called()
        self.import_state.assert_not_called()

    def test_pending_token_also_binds_snapshot(self):
        self._export()
        req = _request("resume")
        req.origin_input_ids[-1] += 1
        with self.assertRaises(ValueError):
            self._restore(req=req)
        self.import_state.assert_not_called()

    def test_wrong_commit_length_does_not_publish(self):
        req = _request("export")
        req.kv.kv_committed_len += 1
        with self.assertRaises(RuntimeError):
            self.src[0]._export(req, handoff._item(req))
        self.src[0].transport.send.assert_not_called()
        self.assertFalse((self.root / f"{KEY}.0.ready.json").exists())

    def test_version_changes_rejected_before_import_and_before_ack(self):
        self._export()
        self.version.return_value = "weights-8"
        with self.assertRaises(ValueError):
            self._restore()
        self.import_state.assert_not_called()
        self.version.return_value = VERSION
        req = self._restore()
        req.output_ids = [13, 17]
        for _ in req.output_ids:
            _record(self.dst[0], req)
        self.version.return_value = "weights-8"
        self.dst[0].release(req)
        self.assertFalse((self.root / f"{KEY}.0.ack.json").exists())

    def test_prefill_or_missing_decode_step_never_acknowledged(self):
        self._export()
        self._finish(0, prefill=True)
        self._finish(1, decode_steps=1)
        self.assertFalse(list(self.root.glob("*.ack.json")))
        self.assertTrue(all(not controller.active for controller in self.dst))

    def test_partial_export_cannot_be_consumed(self):
        self.src[0].release(_request("export"))
        with self.assertRaises(FileNotFoundError):
            self._restore()
        self.assertFalse(list(self.root.glob("*.claim.json")))
        self.import_state.assert_not_called()


if __name__ == "__main__":
    unittest.main()
