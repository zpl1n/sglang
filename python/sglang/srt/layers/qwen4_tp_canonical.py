"""Fixed BF16 partial widths for comparing eager Qwen4 TP2 and TP4 on NPU.

All ranks see the same tokens. Each rank computes its own attention and MoE,
including routing. The fixed tree has four leaves, independent of the world
size. This path favors reproducibility over throughput and memory traffic.
"""

from types import MethodType

import torch
import torch.nn.functional as F

from .qwen4_tp_moe import virtual_moe


def _projections(x, weight, pieces):
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.ndim != 2
        or weight.ndim != 2
        or x.shape[1] != weight.shape[1]
        or x.shape[1] % pieces
    ):
        raise ValueError("Expected divisible BF16 row-parallel projection")
    return torch.stack(
        [
            F.linear(a.contiguous(), b.contiguous())
            for a, b in zip(x.chunk(pieces, dim=1), weight.chunk(pieces, dim=1))
        ]
    )


def _tree(parts):
    if parts.ndim != 3 or parts.size(0) != 4 or parts.dtype != torch.bfloat16:
        raise ValueError("Expected four BF16 partials in global TP order")
    a, b, c, d = parts.float().unbind()
    return ((a + b) + (c + d)).bfloat16()


def _boundary_input(local, group):
    if local.shape[0] * group.world_size != 4:
        raise ValueError("Unexpected number of TP partials")
    if not local.numel():
        return local[0]
    parts = local.new_empty((4, *local.shape[1:]))
    torch.distributed.all_gather_into_tensor(
        parts, local.contiguous(), group=group.device_group
    )
    # The stage boundary still expects one partial per rank. Give it one
    # rounded sum plus additive zeros so it cannot round that sum again.
    if group.rank_in_group == 0:
        return _tree(parts)
    return torch.zeros_like(local[0])


def bind(layer, group, linear_attention):
    """Bind only this layer, without touching checkpoint names or weight data."""
    proj = layer.linear_attn.out_proj if linear_attention else layer.o_proj
    if (
        group.world_size not in (2, 4)
        or proj.bias is not None
        or proj.reduce_results
        or not hasattr(layer.mlp, "topk")
        or layer._decode_moe_comm is not None
    ):
        raise ValueError("Expected Qwen4 TP2 or TP4 with local unfused MoE")
    pieces = 4 // group.world_size

    def row(self, x):
        partials = _projections(x, self.weight, pieces)
        return _boundary_input(partials, group), None

    def moe(self, hidden_states, *args, **kwargs):
        partials = virtual_moe(self, hidden_states, pieces, *args, **kwargs)
        return _boundary_input(partials, group)

    proj.forward = MethodType(row, proj)
    layer.mlp.forward = MethodType(moe, layer.mlp)
