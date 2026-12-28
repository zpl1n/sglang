"""Exact CPU resharding of Qwen4 BF16 SGLang parameters between TP4 and TP2.

Operate on the runtime layout, including fused projections. No HF weights are
consulted. A segment consists of a local width and the number of consecutive
ranks holding the same slice (GQA). All non-sharded values must agree bitwise.
"""

from typing import Optional

import torch


def same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(
            left.contiguous().view(-1).view(torch.uint8),
            right.contiguous().view(-1).view(torch.uint8),
        )
    )


def _layout(name, shape, tp, config):
    """Return (axis, [(rank-local width, rank replication), ...])."""

    def split(axis, parts=1):
        if len(shape) <= axis or shape[axis] % parts:
            raise ValueError(f"{name}: invalid shape {shape}")
        return axis, [(shape[axis] // parts, 1)] * parts

    def packed(*widths):
        if any(w % tp for w in widths):
            raise ValueError(f"{name}: cannot partition {widths} over TP{tp}")
        return 0, [(w // tp, 1) for w in widths]

    if name.startswith(("visual.", "model.visual.")):
        if config.get("mm_enable_dp_encoder"):
            return None, []
        if name.endswith(
            (
                ".attn.qkv_proj.weight",
                ".attn.qkv_proj.bias",
                ".attn.qkv.weight",
                ".attn.qkv.bias",
            )
        ):
            return split(0, 3)
        if name.endswith(
            (".linear_fc1.weight", ".linear_fc1.bias", ".pos_embed.weight")
        ):
            return split(0)
        if name.endswith((".attn.proj.weight", ".linear_fc2.weight")):
            return split(1)
        if name.endswith(
            (
                ".attn.proj.bias",
                ".linear_fc2.bias",
                ".norm1.weight",
                ".norm1.bias",
                ".norm2.weight",
                ".norm2.bias",
                ".merger.norm.weight",
                ".merger.norm.bias",
                ".patch_embed.proj.weight",
                ".patch_embed.proj.bias",
            )
        ):
            return None, []
    elif name.endswith(".qkv_proj.weight"):
        # Q contains interleaved gate rows within each head. KV heads are
        # replicated in consecutive rank groups when there are fewer than TP.
        dim = config["head_dim"]
        heads = config["num_key_value_heads"]
        q = config["num_attention_heads"]
        if heads <= 0 or q % 4 or max(heads, 4) % min(heads, 4):
            raise ValueError(f"{name}: incompatible attention head counts")
        kv = (max(heads // tp, 1) * dim, max(tp // heads, 1))
        return 0, [(2 * dim * (q // tp), 1), kv, kv]
    elif name.endswith(
        (".linear_attn.in_proj_qkvz.weight", ".linear_attn.conv1d.weight")
    ):
        k = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        v = config["linear_num_value_heads"] * config["linear_value_head_dim"]
        return packed(k, k, v, v) if "in_proj_qkvz" in name else packed(k, k, v)
    elif name.endswith(".linear_attn.in_proj_ba.weight"):
        n = config["linear_num_value_heads"]
        return packed(n, n)
    elif name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
        return packed(config["linear_num_value_heads"])
    elif name.endswith((".o_proj.weight", ".linear_attn.out_proj.weight")):
        return split(1)
    elif name.endswith((".mlp.experts.w13_weight", ".mlp.experts.w2_weight")):
        axis = 1 if name.endswith("w13_weight") else 2
        parts = 2 if axis == 1 else 1
        if (
            len(shape) != 3
            or shape[axis] * tp != parts * config["moe_intermediate_size"]
            or shape[3 - axis] != config["hidden_size"]
        ):
            raise ValueError(
                f"{name}: expected stacked, unquantized experts, got {shape}"
            )
        return split(axis, parts)
    elif name.endswith(
        (
            ".mlp.shared_expert.gate_up_proj.weight",
            ".mlp.shared_expert.down_proj.weight",
        )
    ):
        if config.get("replicated_shared_expert"):
            return None, []
        return split(0, 2) if "gate_up" in name else split(1)
    elif name.endswith(
        (
            ".embed_tokens.weight",
            "lm_head.weight",
            ".ple.ple_embedding.ngram_embedding.weight",
        )
    ):
        return split(0)
    elif name.endswith(
        (
            ".norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            ".mlp.gate.weight",
            ".mlp.shared_expert_gate.weight",
            ".indexer.index_qk_proj.weight",
            ".indexer.q_layernorm.weight",
            ".indexer.k_layernorm.weight",
            ".hc_norm.weight",
            ".input_mix_weight_down.weight",
            ".input_mix_weight_up.weight",
            ".block_inject_weight.weight",
            ".ple.conv1d.weight",
            ".ple.key_proj.weight",
            ".ple.value_proj.weight",
            ".ple.norm_conv.weight",
            ".ple.norm_key.weight",
            ".ple.norm_query.weight",
            ".ple.ple_embedding.layer_multipliers",
            ".ple.ple_embedding.ngram_heads_vocab_sizes",
            ".ple.ple_embedding.ngram_heads_offsets",
            ".ple.ple_embedding.ngram_embedding.weight_scale",
        )
    ):
        return None, []
    raise ValueError(f"{name}: unknown Qwen4 parameter layout")


def reshard_parameter(
    name: str,
    shards: list[torch.Tensor],
    target_tp: int,
    config: dict,
    *,
    target_rank: Optional[int] = None,
) -> list[torch.Tensor]:
    """Convert one parameter in source rank order, optionally emitting only one rank.

    The result may alias read-only input tensors. Copy into existing target storage.
    All tensors must be CPU tensors. The config is Qwen4's text_config as a dict.
    """
    source_tp = len(shards)
    if (source_tp, target_tp) not in ((2, 4), (4, 2)):
        raise ValueError(f"{name}: expected TP4 -> TP2 or TP2 -> TP4")
    if target_rank is not None and not 0 <= target_rank < target_tp:
        raise ValueError(f"{name}: invalid target rank")
    ranks = range(target_tp) if target_rank is None else [target_rank]
    first = shards[0]
    if not first.numel() or any(
        x.shape != first.shape or x.dtype != first.dtype or x.device.type != "cpu"
        for x in shards
    ):
        raise ValueError(f"{name}: inconsistent or empty CPU shards")
    if first.dtype not in (torch.bfloat16, torch.float32, torch.int64, torch.int32):
        raise ValueError(f"{name}: unsupported dtype {first.dtype}")
    axis, segments = _layout(name, first.shape, source_tp, config)
    if axis is None:
        if any(not same_bits(first, x) for x in shards[1:]):
            raise ValueError(f"{name}: replicated parameter mismatch")
        return [first for _ in ranks]

    if sum(width for width, _ in segments) != first.size(axis):
        raise ValueError(f"{name}: packed widths do not match {first.shape}")
    outputs = [[] for _ in ranks]
    offset = 0
    for index, (width, copies) in enumerate(segments):
        blocks = [x.narrow(axis, offset, width) for x in shards]
        offset += width
        if copies > 1:
            for i, block in enumerate(blocks):
                if i % copies and not same_bits(block, blocks[i - i % copies]):
                    raise ValueError(f"{name}: KV replica mismatch at rank {i}")
        unique = blocks[::copies]
        # Recalculate KV replication from the global head count, even if the
        # source had one unique head per rank and no duplicate blocks.
        is_kv = (
            index > 0
            and name.endswith(".qkv_proj.weight")
            and not name.startswith(("visual.", "model.visual."))
        )
        target_copies = (
            max(target_tp // config["num_key_value_heads"], 1) if is_kv else 1
        )
        total = len(unique) * width
        if total % (target_tp // target_copies):
            raise ValueError(f"{name}: uneven target split")
        length = total // (target_tp // target_copies)
        for rank, parts in zip(ranks, outputs):
            start = (rank // target_copies) * length
            end = start + length
            while start < end:
                block, local = divmod(start, width)
                n = min(width - local, end - start)
                parts.append(unique[block].narrow(axis, local, n))
                start += n
    return [
        parts[0] if len(parts) == 1 else torch.cat(parts, dim=axis) for parts in outputs
    ]
