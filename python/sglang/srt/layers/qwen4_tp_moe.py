"""Native, local Qwen4 MoE partials for the eager TP consistency probe."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F


def _gate_up(weight, pieces, index):
    """Select the same intermediate channels from both [gate; up] halves."""
    if pieces == 1:
        return weight
    gate, up = weight.chunk(2, dim=-2)
    return torch.cat(
        (gate.chunk(pieces, dim=-2)[index], up.chunk(pieces, dim=-2)[index]),
        dim=-2,
    )


def virtual_moe(mlp, hidden_states, pieces, forward_batch=None, defer_finalize=False):
    """Return [pieces, tokens, hidden] without reducing or writing any weights.

    Each physical rank runs its own router once. Each virtual rank runs both
    GEMMs, SwiGLU, the routed sum and the gated shared branch independently.
    The caller owns the global sum in virtual-rank order. Only the standard
    unquantized ND, EP=1, non-scattered, unfused Qwen4 path is supported.
    """
    experts = mlp.experts
    shared = mlp.shared_expert
    if (
        type(pieces) is not int
        or pieces not in (1, 2)
        or experts.moe_tp_size * pieces != 4
        or experts.moe_ep_size != 1
        or not mlp.moe_a2a_backend.is_none()
        or mlp.enable_shared_expert_fusion
        or shared is None
        or mlp.shared_expert_gate is None
        or mlp.reduce_results
        or defer_finalize
    ):
        raise ValueError(
            "Expected a local TP2 or TP4 Qwen4 MoE with a separate shared expert"
        )

    w13, w2 = experts.w13_weight, experts.w2_weight
    gate_up, down = shared.gate_up_proj.weight, shared.down_proj.weight
    e, h, width = w2.shape
    shared_width = down.shape[1]
    if (
        hidden_states.ndim != 2
        or hidden_states.shape[1] != h
        or e != mlp.num_experts
        or w13.shape != (e, 2 * width, h)
        or gate_up.shape != (2 * shared_width, h)
        or down.shape[0] != h
        or width % pieces
        or shared_width % pieces
        or any(
            t.dtype != torch.bfloat16 for t in (hidden_states, w13, w2, gate_up, down)
        )
        or experts.moe_runner_config.activation != "silu"
        or getattr(experts.moe_runner_config, "swiglu_limit", None)
    ):
        raise ValueError("Expected divisible, unquantized BF16 Qwen4 expert weights")
    if hidden_states.shape[0] == 0:
        return hidden_states.new_empty((pieces, 0, h))

    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul_broadcast, swiglu

    from sglang.srt.hardware_backend.npu.moe.matmul import GroupedMatmul
    from sglang.srt.hardware_backend.npu.moe.routing import (
        npu_moe_finalize_routing,
        npu_moe_init_routing,
    )
    from sglang.srt.hardware_backend.npu.moe.standard_dispatch import get_routing

    mode, gather, group_type = get_routing(experts)
    if mode != -1 or gather:
        raise ValueError("Expected native BF16 routing without TP activation gather")
    logits, _ = mlp.gate(hidden_states)
    topk = mlp.topk(hidden_states, logits)
    ids = topk.topk_ids.to(torch.int32)
    scores = topk.topk_weights.to(hidden_states.dtype)
    routed = npu_moe_init_routing(hidden_states, ids, e, active_num=ids.numel())
    shared_gate = mlp.shared_expert_gate(hidden_states)
    gmm = GroupedMatmul()

    def project(weights, prefix, x):
        return gmm.forward(
            weights,
            prefix,
            x,
            routed.expert_tokens,
            hidden_states.dtype,
            group_list_type=group_type,
            transposed=False,
        )

    def partial(i):
        weights = SimpleNamespace(
            w13_weight=_gate_up(w13, pieces, i),
            w2_weight=w2.chunk(pieces, dim=-1)[i].contiguous(),
        )
        fc1 = project(weights, "w13", routed.hidden_states)
        fc2 = project(weights, "w2", swiglu(fc1))
        out = npu_moe_finalize_routing(
            fc2, routed.expanded_row_idx, topk_weights=scores, topk_ids=ids
        )
        shared_fc1 = F.linear(hidden_states, _gate_up(gate_up, pieces, i))
        shared_fc2 = F.linear(
            shared.act_fn(shared_fc1), down.chunk(pieces, dim=-1)[i].contiguous()
        )
        return out + fused_sigmoid_mul_broadcast(shared_fc2, shared_gate)

    return torch.stack([partial(i) for i in range(pieces)])
