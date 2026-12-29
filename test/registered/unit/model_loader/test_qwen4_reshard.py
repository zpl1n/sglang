"""CPU-only checks of runtime TP shards, including independent target layouts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.weight_sync.qwen4_reshard import reshard_parameter, same_bits
from sglang.srt.weight_sync.qwen4_snapshot import _refresh, qwen4_tp_snapshot
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CFG = dict(
    head_dim=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    linear_num_key_heads=4,
    linear_key_head_dim=1,
    linear_num_value_heads=8,
    linear_value_head_dim=1,
    moe_intermediate_size=8,
    hidden_size=4,
)


def sample(*shape):
    return (
        torch.arange(torch.Size(shape).numel(), dtype=torch.float32)
        .reshape(shape)
        .bfloat16()
    )


def qkv(tp, rank):
    return torch.cat(
        [
            sample(16, 4).chunk(tp)[rank],
            (sample(4, 4) + 100).chunk(2)[rank * 2 // tp],
            (sample(4, 4) + 200).chunk(2)[rank * 2 // tp],
        ]
    )


class TinyModel(nn.Module):
    def __init__(self, tp, rank):
        super().__init__()
        self.config = SimpleNamespace(**CFG)
        self.use_data_parallel = False
        self.model = nn.Module()
        self.model.norm = nn.Module()
        self.model.norm.weight = nn.Parameter(sample(4))
        self.model.qkv_proj = nn.Module()
        self.model.qkv_proj.weight = nn.Parameter(qkv(tp, rank))
        self.register_buffer("gemma_weight", torch.zeros(4))
        self.conv_weights = sample(3, 4)
        self._conv_weights_t = torch.zeros(4, 3)

    def refresh_gemma_weight(self):
        self.gemma_weight.copy_(self.model.norm.weight + 1)


class TestReshard(unittest.TestCase):
    @torch.no_grad()
    def test_refresh_keeps_inference_cache_storage(self):
        model = TinyModel(2, 0)
        with torch.inference_mode():
            cached = model._conv_weights_t = torch.zeros_like(model._conv_weights_t)
        self.assertTrue(torch.is_inference(cached))
        _refresh(model)
        self.assertIs(cached, model._conv_weights_t)
        self.assertTrue(torch.equal(cached, model.conv_weights.t()))

    def test_qkv_and_kv_replicas(self):
        shards = [qkv(4, r) for r in range(4)]
        name = "model.layers.3.qkv_proj.weight"
        converted = reshard_parameter(name, shards, 2, CFG)
        for rank in range(2):
            self.assertTrue(same_bits(converted[rank], qkv(2, rank)))
        for rank, restored in enumerate(reshard_parameter(name, converted, 4, CFG)):
            self.assertTrue(same_bits(restored, shards[rank]))
        shards[3][-1, 0] += 1
        with self.assertRaisesRegex(ValueError, "KV replica"):
            reshard_parameter(name, shards, 2, CFG)

    def test_packed_and_row_parallel(self):
        cases = [
            ("linear_attn.in_proj_qkvz.weight", sample(24, 4), 0, [4, 4, 8, 8]),
            ("linear_attn.in_proj_ba.weight", sample(16, 2), 0, [8, 8]),
            ("linear_attn.conv1d.weight", sample(16, 1, 4), 0, [4, 4, 8]),
            ("linear_attn.out_proj.weight", sample(4, 8), 1, [8]),
            ("mlp.experts.w13_weight", sample(3, 16, 4), 1, [8, 8]),
            ("mlp.experts.w2_weight", sample(3, 4, 8), 2, [8]),
            ("mlp.shared_expert.gate_up_proj.weight", sample(16, 4), 0, [8, 8]),
            ("ple.ple_embedding.ngram_embedding.weight", sample(32, 8), 0, [32]),
        ]
        for suffix, full, axis, widths in cases:
            name = "model.layers.0." + suffix
            pieces = full.split(widths, axis)

            def expected(tp, rank):
                return torch.cat([p.chunk(tp, axis)[rank] for p in pieces], axis)

            with self.subTest(name=name):
                for src, dst in ((4, 2), (2, 4)):
                    shards = [expected(src, r) for r in range(src)]
                    for r, result in enumerate(
                        reshard_parameter(name, shards, dst, CFG)
                    ):
                        self.assertTrue(same_bits(result, expected(dst, r)))

    def test_refuse_ambiguous_or_inconsistent_shards(self):
        shards = [sample(4) for _ in range(4)]
        shards[1][0] = -0.0
        with self.assertRaisesRegex(ValueError, "replicated"):
            reshard_parameter("model.norm.weight", shards, 2, CFG)
        for name in (
            "unknown.weight",
            "model.qkv_proj.weight",
            "model.mlp.experts.w2_weight",
        ):
            with self.assertRaises(ValueError):
                reshard_parameter(name, shards, 2, CFG)
        with self.assertRaises(ValueError):
            reshard_parameter("model.norm.weight", shards, 4, CFG)

    @torch.no_grad()
    def test_trained_snapshot_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reference, stale, wrong, missing = [
                Path(tmp) / label
                for label in ("source", "reference", "stale", "wrong", "missing")
            ]
            for path in (source, reference, stale, wrong, missing):
                path.mkdir()

            def export(model, tp, rank, path, version="step-7", **kwargs):
                qwen4_tp_snapshot(
                    model,
                    tp,
                    rank,
                    action="export",
                    paths=[path],
                    version=version,
                    **kwargs,
                )

            def restore(model, path=None, **kwargs):
                qwen4_tp_snapshot(
                    model,
                    2,
                    0,
                    action="restore",
                    paths=[source],
                    version="step-7",
                    reference_path=path,
                    **kwargs,
                )

            for rank in range(4):
                model = TinyModel(4, rank)
                model.model.qkv_proj.weight.add_(2)
                export(model, 4, rank, source)
            target = TinyModel(2, 0)
            expected = TinyModel(2, 0)
            expected.model.qkv_proj.weight.add_(2)
            export(expected, 2, 0, reference)
            export(expected, 2, 0, stale, version="step-6")
            export(target, 2, 0, wrong)
            del expected.model.norm
            export(expected, 2, 0, missing)

            with self.assertRaisesRegex(ValueError, "verify_reference"):
                restore(target, reference)
            for path, message in (
                (wrong, "reference mismatch"),
                (stale, "version"),
                (missing, "inventory"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    restore(target, path, verify_reference=True, require_changed=True)
                self.assertTrue(same_bits(target.model.qkv_proj.weight, qkv(2, 0)))
            restore(target, reference, verify_reference=True, require_changed=True)
            self.assertTrue(same_bits(target.model.qkv_proj.weight, qkv(2, 0) + 2))
            with self.assertRaisesRegex(ValueError, "no text projection changed"):
                restore(target, reference, verify_reference=True, require_changed=True)
            restore(TinyModel(2, 0), require_changed=True)
            for kwargs in ({"reference_path": reference}, {"require_changed": True}):
                with self.assertRaisesRegex(ValueError, "restore-only"):
                    export(target, 2, 0, source, **kwargs)

    @torch.no_grad()
    def test_changes_must_be_local_text_weights(self):
        def model_for(tp, rank):
            model = TinyModel(tp, rank)
            model.visual = nn.Module()
            model.visual.attn = nn.Module()
            model.visual.attn.qkv_proj = nn.Module()
            model.visual.attn.qkv_proj.weight = nn.Parameter(sample(12 // tp, 4))
            return model

        with tempfile.TemporaryDirectory() as tmp:
            for rank in range(4):
                model = model_for(4, rank)
                model.model.norm.weight.add_(1)
                model.visual.attn.qkv_proj.weight.add_(8)
                if rank == 2:
                    model.model.qkv_proj.weight[0, 0] += 1
                qwen4_tp_snapshot(
                    model, 4, rank, action="export", paths=[tmp], version="v"
                )
            target = model_for(2, 0)
            with self.assertRaisesRegex(ValueError, "no text projection changed"):
                qwen4_tp_snapshot(
                    target,
                    2,
                    0,
                    action="restore",
                    paths=[tmp],
                    version="v",
                    require_changed=True,
                )
            self.assertTrue(same_bits(target.model.norm.weight, sample(4)))
            qwen4_tp_snapshot(
                model_for(2, 1),
                2,
                1,
                action="restore",
                paths=[tmp],
                version="v",
                require_changed=True,
            )

    def test_snapshot_rebuild_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / label for label in ("source", "a", "b", "stale")]
            for path in paths:
                path.mkdir()
            source, a, b, stale = paths

            def transfer(model, tp, rank, action, paths, **kwargs):
                qwen4_tp_snapshot(
                    model,
                    tp,
                    rank,
                    action=action,
                    paths=paths,
                    version="step-7",
                    **kwargs,
                )

            for r in range(4):
                transfer(TinyModel(4, r), 4, r, "export", [source])
            for destination in (a, b):
                for r in range(2):
                    model = TinyModel(2, r)
                    weight = model.model.qkv_proj.weight
                    ptr = weight.data_ptr()
                    with torch.no_grad():
                        weight.zero_()
                    with self.assertRaisesRegex(ValueError, "reference mismatch"):
                        transfer(
                            model, 2, r, "restore", [source], verify_reference=True
                        )
                    transfer(model, 2, r, "restore", [source])
                    self.assertEqual(weight.data_ptr(), ptr)
                    self.assertTrue(same_bits(weight, qkv(2, r)))
                    self.assertTrue(torch.equal(model.gemma_weight, sample(4) + 1))
                    self.assertTrue(
                        torch.equal(model._conv_weights_t, model.conv_weights.T)
                    )
                    transfer(model, 2, r, "export", [destination])
            for r in range(4):
                transfer(
                    TinyModel(4, r), 4, r, "restore", [a, b], verify_reference=True
                )
            for r in range(2):
                model = TinyModel(2, r)
                with torch.no_grad():
                    model.model.qkv_proj.weight[0, 0] += 5
                transfer(model, 2, r, "export", [stale])
            with self.assertRaisesRegex(ValueError, "replicas differ"):
                transfer(TinyModel(4, 0), 4, 0, "restore", [a, stale])
            with self.assertRaisesRegex(ValueError, "version"):
                qwen4_tp_snapshot(
                    TinyModel(2, 0),
                    2,
                    0,
                    action="restore",
                    paths=[source],
                    version="step-8",
                )
            with self.assertRaisesRegex(ValueError, "distinct"):
                transfer(TinyModel(4, 0), 4, 0, "restore", [a, a])


if __name__ == "__main__":
    unittest.main()
