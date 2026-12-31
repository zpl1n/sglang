"""A temporary pure TP2 placement inside an idle, four-rank Qwen4 NPU engine.

All four scheduler processes construct the binding once, in order. SRT sees
a two-rank WORLD during embedded forwards. PyTorch's default WORLD is never
replaced. Cross-replica RPC acknowledgements belong outside activate().
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.runtime_context import RuntimeContext
    from sglang.srt.server_args import ServerArgs

# use_context changes process globals. Even separate bindings must not overlap.
_scope = Lock()
_PARTITIONS = ((0, 1), (2, 3))
_STRIDED = ((0, 2), (1, 3))


def _partitions():
    # Adjacent TP4 ranks contribute the two halves of one TP2 shard.
    # With strided replicas each TP4 rank can restore from local storage.
    return _STRIDED if os.getenv("SGLANG_QWEN4_PD_STRIDED") == "1" else _PARTITIONS


def _graph_requested():
    return os.environ.get("SGLANG_QWEN4_PD_GRAPH") == "1"


def _tp2_args(primary):
    import msgspec

    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )

    # Keep the validated device, model and operator decisions. Re-running CLI
    # resolution would re-probe the checkpoint and alter process-wide settings.
    # Supply both raw fields (for direct readers) and the final declaration
    # (for the published bags). Never share the TP4 ModelConfig memo.
    if not getattr(primary, "_resolution_finished", False):
        raise ValueError("Expected a resolved TP4 configuration")
    graph = _graph_requested()
    changes = dict(
        tp_size=2,
        load_format="dummy",
        startup_weight_load_mode="serial",
        weight_cache_mode="off",
        weight_loader_prefetch_checkpoints=False,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        enable_memory_saver=False,
        enable_return_routed_experts=graph and primary.enable_return_routed_experts,
        enable_pd_role_switch=False,
        disaggregation_mode="null",
        enable_torch_compile=False,
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=not graph,
        disable_cuda_graph=not graph,
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED),
            decode=(
                PhaseConfig(backend=Backend.FULL, max_bs=1, bs=[1])
                if graph
                else PhaseConfig(backend=Backend.DISABLED)
            ),
        ),
        max_running_requests=1,
        context_length=4096,
        max_total_tokens=4096,
        mem_fraction_static=0.93,
        gated_launch_port=None,
    )
    fields = msgspec.structs.asdict(primary)
    fields.update(changes)
    args = type(primary)(**deepcopy(fields))
    # caller_supplied() consults this snapshot when computing KV sizing.
    # The embedded runner has explicit limits independent of its parent.
    args._raw_input = msgspec.structs.asdict(args)
    args._resolved_overrides = deepcopy(getattr(primary, "_resolved_overrides", []))
    declare_resolution(args, "qwen4.embedded_tp2", **changes)
    args._resolution_finished = primary._resolution_finished
    return args


def _dp_state(wrapper):
    # These per-forward fields still live on the class, outside RuntimeContext.
    return (
        wrapper._global_dp_buffer_len,
        wrapper._local_dp_buffer_len,
        wrapper._dp_max_padding,
        wrapper._global_num_tokens,
        wrapper._global_num_tokens_gpu,
    )


@dataclass(eq=False)
class TP2Binding:
    context: RuntimeContext
    server_args: ServerArgs
    rank: int
    replica: int
    _owner: RuntimeContext
    _attention: object
    exchange_group: object | None = None
    _dp: tuple = (0, 0, False, None, None)

    @contextmanager
    def activate(self):
        """Enter only from the constructing scheduler, after all work drains."""
        from sglang.srt import runtime_context as runtime
        from sglang.srt.distributed import parallel_state as ps
        from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper as dp
        from sglang.srt.layers.layer_boundary.adapters import attention

        if not _scope.acquire(blocking=False):
            raise RuntimeError("Overlapping TP2 activations are unsafe")
        try:
            if runtime.get_context() is not self._owner:
                raise RuntimeError("TP2 binding belongs to a different TP4 context")
            # Public accessors use the context. Keep legacy module aliases in
            # sync as well. Singleton PP/EP/CP/MoE-DP groups stay on this rank.
            saved = ps._WORLD, ps._TP, ps._ATTN_TP, ps._MOE_TP
            original_attention = attention.ATTN_TP_CONTEXT
            original_dp = _dp_state(dp)
            with runtime.use_context(self.context):
                try:
                    ps._WORLD = ps._TP = ps._ATTN_TP = ps._MOE_TP = (
                        self.context.parallel.tp_group
                    )
                    attention.ATTN_TP_CONTEXT = self._attention
                    dp.set_dp_buffer_len(*self._dp)
                    yield self
                finally:
                    ps._WORLD, ps._TP, ps._ATTN_TP, ps._MOE_TP = saved
                    attention.ATTN_TP_CONTEXT = original_attention
                    self._dp = _dp_state(dp)
                    dp.set_dp_buffer_len(*original_dp)
        finally:
            _scope.release()


def _prepare(scheduler, partitions):
    from sglang.srt import runtime_context as runtime

    owner = runtime.assert_published(scheduler.server_args, role="scheduler")
    p = owner.parallel
    world = p.world_group
    gpu_id = runtime.get_device().gpu_id
    if (
        runtime.get_device().device != "npu"
        or p.tp_size != 4
        or p.attn_tp_size != 4
        or p.moe_tp_size != 4
        or p.pp_size != 1
        or p.dp_size != 1
        or p.attn_dcp_size != 1
        or p.shared_experts_tp_size not in (None, 1)
        or p.lm_head_vp_size != 1
        or p.nnodes != 1
        or world.local_rank != gpu_id
        or tuple(world.ranks) != (0, 1, 2, 3)
        or tuple(p.tp_group.ranks) != tuple(world.ranks)
        or world.rank_in_group != p.tp_rank
    ):
        raise ValueError("Expected a single-node pure TP4 NPU engine")

    replica = next(i for i, ranks in enumerate(partitions) if p.tp_rank in ranks)
    rank = partitions[replica].index(p.tp_rank)
    args = _tp2_args(scheduler.server_args)
    context = runtime.create_context(
        args,
        role="scheduler",
        ranks=runtime.SpawnRanks(world_rank=rank, gpu_id=gpu_id),
    )
    # NPU MoE-EP must keep its own communicator even at width one.
    singletons = {
        name: getattr(p, name)
        for name in ("pp_group", "attn_cp_group", "moe_ep_group", "moe_dp_group")
    }
    for name, group in singletons.items():
        if tuple(group.ranks) != (p.tp_rank,):
            raise ValueError(f"Invalid singleton {name} on rank {p.tp_rank}")
    context.parallel.override_permanently(**singletons)
    return TP2Binding(context, args, rank, replica, owner, None)


def build_tp2_context(scheduler) -> TP2Binding:
    """Collective on the original TP4 CPU group. Hold the binding for reuse."""
    import torch.distributed as dist

    from sglang.srt import runtime_context as runtime
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    from sglang.srt.layers.layer_boundary.adapters.attention import AttnTpContext
    from sglang.srt.layers.moe.utils import initialize_moe_config

    world = runtime.get_parallel().world_group
    if world.world_size != 4 or world.cpu_group is None:
        raise ValueError("TP2 creation requires the original TP4 control group")
    # No rank can enter new_group while another rejects its local configuration.
    partitions = _partitions()
    error = None
    try:
        binding = _prepare(scheduler, partitions)
        binding._attention = AttnTpContext()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    votes = [None] * 4
    dist.all_gather_object(votes, (error, partitions), group=world.cpu_group)
    if any(vote != (None, partitions) for vote in votes):
        raise RuntimeError(f"TP2 preflight failed: {votes}")

    # GroupCoordinator constructs both HCCL and Gloo for each partition in
    # the same order on all ranks. Device indices are not subgroup ranks.
    group = ps.init_model_parallel_group(
        [list(ranks) for ranks in partitions],
        local_rank=world.local_rank,
        backend="hccl",
        group_name="qwen4_tp2",
        use_pynccl=False,
        use_custom_allreduce=False,
    )
    if (
        tuple(group.ranks) != partitions[binding.replica]
        or group.rank_in_group != binding.rank
        or group.cpu_group is None
        or group.device_group is None
    ):
        raise RuntimeError("Invalid TP2 process group")
    if partitions == _STRIDED:
        # All four workers call new_group in identical order, including
        # nonmembers. Retain only the local pair for the weight exchange.
        for pair in _PARTITIONS:
            exchange = dist.new_group(ranks=list(pair), backend="hccl")
            if world.rank_in_group in pair:
                binding.exchange_group = exchange
        if binding.exchange_group is None:
            raise RuntimeError("Missing TP4 shard exchange group")
    binding.context.parallel.override_permanently(
        world_group=group,
        tp_group=group,
        attn_tp_group=group,
        moe_tp_group=group,
    )
    with binding.activate():
        initialize_dp_attention(binding.server_args)
        initialize_moe_config()
    return binding
