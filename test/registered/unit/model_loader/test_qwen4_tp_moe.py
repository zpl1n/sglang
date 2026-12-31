"""CPU emulation of the Ascend contracts used in the Qwen4 TP probe."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.qwen4_tp_moe import virtual_moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _activate(x):
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


def _route(x, ids, n_experts, active_num):
    assert ids.dtype == torch.int32 and ids.numel() == active_num
    keys = ids.flatten().long()
    order = keys.argsort()
    return SimpleNamespace(
        hidden_states=x[order // ids.size(1)],
        expanded_row_idx=order.argsort(),
        expert_tokens=torch.bincount(keys, minlength=n_experts),
    )


def _finalize(y, order, topk_weights, topk_ids):
    assert topk_weights.dtype == y.dtype
    return (y[order].view(*topk_ids.shape, -1) * topk_weights.unsqueeze(-1)).sum(1)


class _GMM:
    def forward(self, layer, name, x, counts, dtype, group_list_type, transposed):
        assert group_list_type == 1 and not transposed
        weights = getattr(layer, name + "_weight")
        assert weights.is_contiguous() and weights.dtype == dtype
        return torch.cat(
            [
                F.linear(xs, w)
                for xs, w in zip(x.split(counts.tolist()), weights, strict=True)
            ]
        )


class TestVirtualMoe(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(1234)

        def make(*shape):
            return torch.randn(*shape, generator=gen).bfloat16()

        self.x = make(3, 8)
        self.w13 = make(4, 16, 8)
        self.w2 = make(4, 8, 8)
        self.gate_up = make(24, 8)
        self.down = make(8, 12)
        self.router = make(4, 8)
        self.shared_gate = make(1, 8)
        npu = "sglang.srt.hardware_backend.npu.moe."
        modules = {
            "sgl_kernel_npu.operators.activation": SimpleNamespace(
                swiglu=_activate,
                fused_sigmoid_mul_broadcast=lambda x, g: x * g.sigmoid(),
            ),
            npu + "matmul": SimpleNamespace(GroupedMatmul=_GMM),
            npu + "routing": SimpleNamespace(
                npu_moe_init_routing=_route, npu_moe_finalize_routing=_finalize
            ),
            npu + "standard_dispatch": SimpleNamespace(
                get_routing=lambda _: (-1, False, 1)
            ),
        }
        cm = patch.dict(sys.modules, modules)
        cm.start()
        self.addCleanup(cm.stop)

    def block(self, tp, rank):
        def packed(w):
            gate, up = w.chunk(2, -2)
            return torch.cat((gate.chunk(tp, -2)[rank], up.chunk(tp, -2)[rank]), -2)

        def topk(x, logits):
            scores, ids = logits.float().topk(2)
            return SimpleNamespace(topk_ids=ids, topk_weights=scores.softmax(-1))

        return SimpleNamespace(
            moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
            reduce_results=False,
            enable_shared_expert_fusion=False,
            num_experts=4,
            experts=SimpleNamespace(
                moe_tp_size=tp,
                moe_ep_size=1,
                moe_runner_config=SimpleNamespace(activation="silu"),
                w13_weight=packed(self.w13),
                w2_weight=self.w2.chunk(tp, -1)[rank].contiguous(),
            ),
            shared_expert=SimpleNamespace(
                gate_up_proj=SimpleNamespace(weight=packed(self.gate_up)),
                down_proj=SimpleNamespace(
                    weight=self.down.chunk(tp, -1)[rank].contiguous()
                ),
                act_fn=_activate,
            ),
            gate=Mock(side_effect=lambda x: (F.linear(x, self.router), None)),
            topk=Mock(side_effect=topk),
            shared_expert_gate=lambda x: F.linear(x, self.shared_gate),
        )

    def test_real_local_routes_and_independent_shared_and_routed_slices(self):
        reference = []
        for rank in range(4):
            mlp = self.block(4, rank)
            result = virtual_moe(mlp, self.x, 1)
            self.assertEqual(result.shape, (1, 3, 8))
            reference.append(result[0])
        for rank in range(2):
            mlp = self.block(2, rank)
            weights = [
                self.x,
                mlp.experts.w13_weight,
                mlp.experts.w2_weight,
                mlp.shared_expert.gate_up_proj.weight,
                mlp.shared_expert.down_proj.weight,
            ]
            saved = [x.clone() for x in weights]
            got = virtual_moe(mlp, self.x, 2, None, defer_finalize=False)
            mlp.gate.assert_called_once()
            mlp.topk.assert_called_once()
            torch.testing.assert_close(
                got, torch.stack(reference[rank * 2 : rank * 2 + 2]), rtol=0, atol=0
            )
            for before, after in zip(saved, weights, strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            mlp.shared_expert.down_proj.weight.zero_()
            routed = virtual_moe(mlp, self.x, 2)
            self.assertFalse(torch.equal(got, routed))
            mlp.gate.side_effect = lambda x: (-F.linear(x, self.router), None)
            self.assertFalse(torch.equal(routed, virtual_moe(mlp, self.x, 2)))

    def test_reject_invalid_layout_before_routing(self):
        mlp = self.block(2, 0)
        self.assertEqual(virtual_moe(mlp, self.x[:0], 2).shape, (2, 0, 8))
        for pieces in (1, 3, True):
            with self.subTest(pieces=pieces), self.assertRaises(ValueError):
                virtual_moe(mlp, self.x, pieces)
        with self.assertRaises(ValueError):
            virtual_moe(mlp, self.x.float(), 2)
        with self.assertRaises(ValueError):
            virtual_moe(mlp, self.x, 2, defer_finalize=True)
        mlp.experts.moe_ep_size = 2
        with self.assertRaises(ValueError):
            virtual_moe(mlp, self.x, 2)
        mlp.gate.assert_not_called()
