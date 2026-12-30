"""Four-process CPU checks for the resident Qwen4 device transfer protocol."""

import json
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from sglang.srt.weight_sync import qwen4_inplace_transfer as transfer
from sglang.srt.weight_sync.qwen4_reshard import same_bits
from sglang.srt.weight_sync.qwen4_snapshot import _parameters
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _sample(*shape):
    return torch.arange(torch.Size(shape).numel()).reshape(shape).bfloat16()


class TinyModel(nn.Module):
    def __init__(self, tp, rank):
        super().__init__()
        self.config = SimpleNamespace(
            head_dim=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            linear_num_key_heads=4,
            linear_key_head_dim=1,
            linear_num_value_heads=8,
            linear_value_head_dim=1,
            moe_intermediate_size=8,
            hidden_size=4,
            shared_expert_intermediate_size=8,
        )
        self.use_data_parallel = False

        # Build independently from full matrices, without the transfer planner.
        def add(name, tensor, buffer=False):
            parent = self
            *parts, key = name.split(".")
            for part in parts:
                if not hasattr(parent, part):
                    setattr(parent, part, nn.Module())
                parent = getattr(parent, part)
            if buffer:
                parent.register_buffer(key, tensor.clone())
            else:
                setattr(parent, key, nn.Parameter(tensor.clone()))

        def packed(shape, axis, widths):
            full = _sample(*shape)
            return torch.cat(
                [p.chunk(tp, axis)[rank] for p in full.split(widths, axis)], axis
            )

        kv = rank * 2 // tp
        add(
            "model.qkv_proj.weight",
            torch.cat(
                [
                    _sample(16, 4).chunk(tp)[rank],
                    (_sample(4, 4) + 100).chunk(2)[kv],
                    (_sample(4, 4) + 200).chunk(2)[kv],
                ]
            ),
        )
        add("model.norm.weight", _sample(4))
        add("model.o_proj.weight", _sample(8, 4).t().chunk(tp, 1)[rank])
        add("model.linear_attn.in_proj_qkvz.weight", packed((24, 4), 0, [4, 4, 8, 8]))
        add("model.mlp.shared_expert.gate_up_proj.weight", packed((16, 4), 0, [8, 8]))
        add("model.mlp.experts.w13_weight", packed((3, 16, 4), 1, [8, 8]))
        add("model.mlp.experts.w2_weight", _sample(3, 4, 8).chunk(tp, 2)[rank])
        add("model.visual.attn.qkv_proj.weight", packed((24, 4), 0, [8, 8, 8]))
        add(
            "model.ple.ple_embedding.ngram_embedding.weight",
            _sample(32, 132).chunk(tp)[rank],
        )
        add("model.ple.ple_embedding.layer_multipliers", torch.arange(4), True)
        add("model.ple.ple_embedding.ngram_heads_offsets", torch.arange(4).int(), True)
        add(
            "model.ple.ple_embedding.ngram_embedding.weight_scale",
            _sample(4).float(),
            True,
        )
        self.register_buffer("gemma_weight", torch.zeros(4))

    def refresh_gemma_weight(self):
        self.gemma_weight.copy_(self.model.norm.weight + 1)


@torch.no_grad()
def _exercise(rank):
    case = unittest.TestCase()
    tp4, tp2 = TinyModel(4, rank), TinyModel(2, rank % 2)
    expected = TinyModel(2, rank % 2)
    for model in (tp4, expected):
        model.model.qkv_proj.weight.add_(3)
    pointers = {k: p.data_ptr() for k, p in _parameters(tp2).items()}
    for tensor in _parameters(tp2).values():
        tensor.zero_()

    def run(tp=4, **kwargs):
        src, dst = (tp4, tp2) if tp == 4 else (tp2, tp4)
        return transfer.transfer_weights(
            src,
            dst,
            source_tp=tp,
            rank=rank,
            group=dist.group.WORLD,
            **kwargs,
        )

    # The entire tiny model fits in one bucket per (replication, dtype).
    # Compare against an independently sharded target, including noncontiguous
    # projections, GQA, fused expert weights and mixed-dtype PLE buffers.
    def fused(tp):
        src, dst = (tp4, tp2) if tp == 4 else (tp2, tp4)
        pieces, _, _ = transfer._plan(src, dst, tp, rank, torch.device("cpu"))
        keys = {
            (copies, send[0].dtype)
            for _, segments in pieces
            for copies, send, _ in segments
        }
        out = run(tp, verify=False, bucket_bytes=8192)
        case.assertEqual(out["gather_calls"], len(keys))
        case.assertLess(out["gather_calls"], out["param_count"])
        case.assertEqual(
            out["gather_bytes"], sum(p.nbytes for p in _parameters(src).values())
        )
        case.assertEqual(out["wire_bytes"] % transfer._WIRE_ALIGNMENT, 0)
        case.assertGreaterEqual(out["wire_bytes"], out["gather_bytes"])
        case.assertLess(
            out["wire_bytes"] - out["gather_bytes"],
            len(keys) * transfer._WIRE_ALIGNMENT,
        )

    fused(4)
    for name, value in _parameters(expected).items():
        case.assertTrue(same_bits(_parameters(tp2)[name], value), name)
    original = {k: p.clone() for k, p in _parameters(tp4).items()}
    for param in _parameters(tp4).values():
        param.zero_()
    fused(2)
    for name, value in original.items():
        case.assertTrue(same_bits(_parameters(tp4)[name], value), name)
    with case.assertRaisesRegex(ValueError, "plans"):
        run(bucket_bytes=8192 if rank == 0 else 4096)
    with case.assertRaisesRegex(RuntimeError, "preflight"):
        run(bucket_bytes=15)
    for tensor in _parameters(tp2).values():
        tensor.zero_()

    with patch.object(transfer, "_CHUNK_BYTES", 256):
        result = run()
        json.dumps(result)
        case.assertEqual(result["target_rank"], rank % 2)
        case.assertTrue(result["verify"])
        params = _parameters(tp2)
        case.assertEqual(result["param_count"], len(params))
        case.assertEqual(
            result["bytes_written"], sum(p.nbytes for p in params.values())
        )
        case.assertGreater(result["gather_calls"], len(params))
        for name, value in _parameters(expected).items():
            case.assertEqual(params[name].data_ptr(), pointers[name])
            case.assertTrue(same_bits(params[name], value), name)
        case.assertTrue(torch.equal(tp2.gemma_weight, expected.model.norm.weight + 1))
        run(2, verify_reference=True)
        tp4.model.qkv_proj.weight.zero_()
        case.assertFalse(run(2, verify=False)["verify"])
        case.assertTrue(
            same_bits(
                tp4.model.qkv_proj.weight, TinyModel(4, rank).model.qkv_proj.weight + 3
            )
        )

        # Every negative case must return on all ranks. The subsequent collective
        # also catches divergent call sequences or a hung peer.
        with case.assertRaisesRegex(RuntimeError, "preflight"):
            transfer.transfer_weights(
                tp4,
                tp2,
                source_tp=4,
                rank=0 if rank == 1 else rank,
                group=dist.group.WORLD,
            )
        with case.assertRaisesRegex(ValueError, "plans"):
            run(verify=rank != 3)

        if rank == 3:
            tp2.model.qkv_proj.weight[0, 0].add_(1)
        with case.assertRaisesRegex(RuntimeError, "checking"):
            run(2, verify=False)
        if rank == 3:
            tp2.model.qkv_proj.weight[0, 0].sub_(1)
        if rank == 1:
            tp4.model.qkv_proj.weight[-1, 0].add_(8)
        with case.assertRaisesRegex(RuntimeError, "checking"):
            run()
        if rank == 1:
            tp4.model.qkv_proj.weight[-1, 0].sub_(8)
        if rank == 2:
            tp4.model.norm.weight[0] = -0.0
        with case.assertRaisesRegex(RuntimeError, "checking"):
            run()
        before = tp4.model.norm.weight.clone()
        with case.assertRaisesRegex(RuntimeError, "checking"):
            run(2, verify_reference=True)
        case.assertTrue(same_bits(tp4.model.norm.weight, before))

    _exercise_strided(rank)


@torch.no_grad()
def _exercise_strided(rank):
    from sglang.srt.weight_sync.qwen4_strided import StridedTransfer

    groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
    tp4 = TinyModel(4, rank)
    tp2 = TinyModel(2, rank // 2)
    original = {name: p.clone() for name, p in _parameters(tp4).items()}
    expected = {name: p.clone() for name, p in _parameters(tp2).items()}
    for p in _parameters(tp2).values():
        p.zero_()
    plan = StridedTransfer(
        tp4,
        tp2,
        rank=rank,
        group=dist.group.WORLD,
        exchange_group=groups[rank // 2],
        bucket_bytes=512,
    )
    check = unittest.TestCase()
    with check.assertRaisesRegex(RuntimeError, "verified"):
        plan.run(4, False)
    for verify in [True, False, False, True]:
        out = plan.run(4, verify)
        check.assertGreater(out["gather_calls"], 2)
        check.assertEqual(out["target_rank"], rank // 2)
        for name, p in _parameters(tp2).items():
            check.assertTrue(same_bits(p, expected[name]), name)
        if not verify:
            # A no-op would pass an unchanged fixed-weight round trip.
            for p in _parameters(tp4).values():
                p.zero_()
        restored = plan.run(2, verify)
        check.assertEqual(restored["gather_calls"], 0)
        check.assertEqual(restored["wire_bytes"], 0)
        for name, p in _parameters(tp4).items():
            check.assertTrue(same_bits(p, original[name]), name)
    plan.run(4, True)
    if rank == 1:
        tp2.model.qkv_proj.weight[0, 0].add_(1)
    with check.assertRaisesRegex(RuntimeError, "audit comparison"):
        plan.run(2, True)


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=4, timeout=timedelta(seconds=45)
    )
    try:
        _exercise(rank)
    finally:
        dist.destroy_process_group()


class TestInplaceTransfer(unittest.TestCase):
    def test_fast_path_collectives_and_checks(self):
        source, target = TinyModel(4, 0), TinyModel(2, 0)
        storage = {
            t.untyped_storage().data_ptr()
            for model in (source, target)
            for t in _parameters(model).values()
        }

        # Mirror the local payload into all slots to exercise real packing,
        # padding and scatter without requiring a Gloo transport.
        def mirror(out, data, group):
            out.view(4, -1).copy_(data)

        with (
            patch.object(transfer, "dist") as pg,
            patch.object(transfer, "same_bits", wraps=same_bits) as checks,
        ):
            pg.get_world_size.return_value = 4
            pg.get_rank.return_value = 0
            pg.get_backend.return_value = "gloo"
            pg.all_gather_into_tensor.side_effect = mirror
            stats = transfer.transfer_weights(
                source,
                target,
                source_tp=4,
                rank=0,
                group=None,
                verify=False,
                bucket_bytes=8192,
            )
            # The first AllGather only checks that the plans agree.
            payloads = [c.args[1] for c in pg.all_gather_into_tensor.call_args_list[1:]]
            self.assertEqual(len(payloads), stats["gather_calls"])
            self.assertLess(len(payloads), stats["param_count"])
            self.assertEqual(sum(t.nbytes for t in payloads), stats["wire_bytes"])
            self.assertTrue(all(t.nbytes % 512 == 0 for t in payloads))
            self.assertEqual(len({t.data_ptr() for t in payloads}), 1)
            # Only packed source replicas are compared. Neither model's
            # individual parameters participate in a performance-mode check.
            self.assertTrue(checks.called)
            for check in checks.call_args_list:
                for t in check.args:
                    self.assertNotIn(t.untyped_storage().data_ptr(), storage)

    def test_pipeline_fences_after_next_submit_and_drains(self):
        from sglang.srt.weight_sync import qwen4_strided as s

        events = []
        batches = []
        for i in range(5):
            buf = torch.zeros(2, dtype=torch.int32)
            batches.append(s._Batch(buf, buf.clone(), [], [], buf.nbytes))

        def enqueue(out, src, *, group, async_op):
            self.assertTrue(async_op)
            i = next(k for k, b in enumerate(batches) if b.send is src)
            events.append(("send", i))

            class Work:
                def wait(self):
                    events.append(("wait", i))

            return Work()

        with patch.object(s.dist, "all_gather_into_tensor", side_effect=enqueue):
            s._pipeline(batches, None)
        expected = [("send", 0)]
        for i in range(1, len(batches)):
            expected.extend([("send", i), ("wait", i - 1)])
        self.assertEqual(events, expected + [("wait", 4)])

    def test_invalid_target_layout(self):
        source, target = TinyModel(4, 0), TinyModel(2, 0)
        target.model.o_proj.weight = nn.Parameter(_sample(4, 5))
        with self.assertRaisesRegex(ValueError, "incompatible shard widths"):
            transfer._plan(source, target, 4, 0, torch.device("cpu"))
        target.model.o_proj.weight = nn.Parameter(_sample(7, 4))
        with self.assertRaisesRegex(ValueError, "non-sharded dimensions differ"):
            transfer._plan(source, target, 4, 0, torch.device("cpu"))

    @unittest.skipUnless(dist.is_gloo_available(), "Gloo required")
    def test_four_rank_round_trip(self):
        if sys.platform == "win32":
            # Some Windows builds expose Gloo without any transport device.
            try:
                dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
            except RuntimeError as error:
                if "unsupported gloo device" in str(error):
                    self.skipTest(str(error))
                raise
        with tempfile.TemporaryDirectory() as tmp:
            store = (Path(tmp).resolve() / "rendezvous").as_uri()
            torch.multiprocessing.spawn(_worker, args=(store,), nprocs=4)


if __name__ == "__main__":
    unittest.main()
