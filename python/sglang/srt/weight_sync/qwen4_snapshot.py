"""Private, file-backed snapshots for rebuilding standalone Qwen4 engines.

The caller must keep the engines idle and use a fresh private directory and a
single weight version for the whole operation. Discard a failed target engine.
"""

from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .qwen4_reshard import reshard_parameter, same_bits


def _metadata(tp, rank, version):
    return {
        "format": "sglang-qwen4-bf16-v1",
        "tp": str(tp),
        "rank": str(rank),
        "version": version,
    }


def _parameters(model):
    # named_parameters de-duplicates GDN aliases. Also carry checkpoint PLE
    # buffers, excluding caches computed from parameters and request state.
    params = dict(model.named_parameters())
    for name, buf in model.named_buffers():
        if ".ple.ple_embedding." in name and name.endswith(
            (
                ".layer_multipliers",
                ".ngram_heads_offsets",
                ".ngram_heads_vocab_sizes",
                ".weight_scale",
            )
        ):
            params[name] = buf
    return params


def _config(model, params):
    cfg = model.config
    fields = (
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "moe_intermediate_size",
        "hidden_size",
    )
    config = {field: getattr(cfg, field) for field in fields}
    config["mm_enable_dp_encoder"] = model.use_data_parallel
    # Some MoE backends replicate the shared expert rather than sharding it.
    modes = {
        param.size(0) == 2 * cfg.shared_expert_intermediate_size
        for name, param in params.items()
        if name.endswith(".mlp.shared_expert.gate_up_proj.weight")
    }
    if len(modes) > 1:
        raise ValueError("Inconsistent shared expert layout")
    config["replicated_shared_expert"] = True in modes
    return config


def _refresh(model):
    for layer in model.modules():
        refresh = getattr(layer, "refresh_gemma_weight", None)
        if refresh is not None:
            refresh()
        # The Ascend GDN kernel caches a contiguous transpose on first use.
        cached = getattr(layer, "_conv_weights_t", None)
        if cached is not None:
            cached.copy_(layer.conv_weights.transpose(0, 1))


def _open_sources(stack, paths, tp, version, params):
    source_tp = 4 if tp == 2 else 2
    sources = []
    for path in paths:
        group = []
        for rank in range(source_tp):
            file = path / f"rank-{rank}" / "weights.safetensors"
            reader = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            if reader.metadata() != _metadata(source_tp, rank, version):
                raise ValueError(f"Wrong TP, rank or weight version in {file}")
            if set(reader.keys()) != params.keys():
                raise ValueError(f"Parameter inventory mismatch in {file}")
            group.append(reader)
        sources.append(group)
    return sources


def _convert(sources, name, config, tp, rank):
    shards = [reader.get_tensor(name) for reader in sources[0]]
    if len(sources) == 2:
        # Never silently choose a winner if the two TP2 engines diverged.
        for i, reader in enumerate(sources[1]):
            if not same_bits(shards[i], reader.get_tensor(name)):
                raise ValueError(f"{name}: TP2 replicas differ at rank {i}")
    return reshard_parameter(name, shards, tp, config, target_rank=rank)[0]


@torch.no_grad()
def qwen4_tp_snapshot(
    model, tp, rank, *, action, paths, version, verify_reference=False
):
    """Export one TP rank, or restore it from one TP4 or two TP2 snapshots."""
    if (
        tp not in (2, 4)
        or not 0 <= rank < tp
        or not isinstance(version, str)
        or not version
    ):
        raise ValueError("Expected TP2/TP4, a valid rank and an explicit version")
    if action not in ("export", "restore"):
        raise ValueError(f"Unknown snapshot action {action!r}")
    roots = [Path(p).resolve(strict=True) for p in paths]
    count = 2 if action == "restore" and tp == 4 else 1
    if (
        len(roots) != count
        or len(set(roots)) != count
        or not all(p.is_dir() for p in roots)
    ):
        raise ValueError(f"Expected {count} distinct snapshot directories")

    params = _parameters(model)
    if not params:
        raise ValueError("No parameters to reshard")
    if action == "export":
        directory = roots[0] / f"rank-{rank}"
        directory.mkdir(mode=0o700)
        temporary = directory / "partial.safetensors"
        save_file(
            {key: p.detach().cpu().contiguous() for key, p in params.items()},
            temporary,
            metadata=_metadata(tp, rank, version),
        )
        temporary.rename(directory / "weights.safetensors")
        return

    config = _config(model, params)
    with ExitStack() as stack:
        sources = _open_sources(stack, roots, tp, version, params)
        # Finish local preflight before changing any parameter. Recompute one
        # parameter at a time so neither pass needs an unsharded model in RAM.
        for name, param in params.items():
            result = _convert(sources, name, config, tp, rank)
            if result.shape != param.shape or result.dtype != param.dtype:
                raise ValueError(f"{name}: target shape or dtype mismatch")
            if verify_reference and not same_bits(param.cpu(), result):
                raise ValueError(
                    f"{name}: independent TP{tp} reference mismatch at rank {rank}"
                )
            del result
        for name, param in params.items():
            result = _convert(sources, name, config, tp, rank)
            param.copy_(result)
            if not same_bits(param.cpu(), result):
                raise ValueError(f"{name}: TP{tp} readback mismatch at rank {rank}")
            del result
    _refresh(model)
