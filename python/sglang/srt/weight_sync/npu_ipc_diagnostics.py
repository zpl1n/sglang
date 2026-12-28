"""Opt-in scheduler diagnostics for Ascend weight handoff and TP collectives."""

import os
from contextlib import contextmanager

import torch


def _tp_context():
    from sglang.srt.runtime_context import get_parallel, is_control_broadcast_local

    return get_parallel().tp_group, is_control_broadcast_local()


def _location(group):
    return f"rank={group.rank_in_group} world={group.world_size} device={group.device}"


@contextmanager
def _check_tp_stage(group, label):
    # Vote on the CPU group even after a device error. No peer should enter the
    # next HCCL call after a local allocation, synchronization or value failure.
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    failed = [None] * group.world_size
    torch.distributed.all_gather_object(
        failed, error is not None, group=group.cpu_group
    )
    if any(failed):
        ranks = [i for i, flag in enumerate(failed) if flag]
        raise RuntimeError(f"{label} failed_ranks={ranks}") from error


def probe_npu_tp(phase: str) -> None:
    if os.environ.get("SGLANG_NPU_TP_DIAGNOSTICS") != "1":
        return
    group, local_control = _tp_context()
    if group.device.type != "npu":
        return
    label = (
        f"SGLANG_NPU_TP phase={phase} {_location(group)} "
        f"HCCL_OP_EXPANSION_MODE={os.getenv('HCCL_OP_EXPANSION_MODE', 'unset')} "
        f"TASK_QUEUE_ENABLE={os.getenv('TASK_QUEUE_ENABLE', 'unset')} "
        f"MULTI_STREAM_MEMORY_REUSE={os.getenv('MULTI_STREAM_MEMORY_REUSE', 'unset')}"
    )
    if local_control or group.world_size < 2:
        raise RuntimeError(f"{label} requires full TP control broadcast and TP > 1")
    for size in (1024, 2 << 20):
        sample = f"{label} bytes={size}"
        print(f"{sample} status=begin", flush=True)
        with _check_tp_stage(group, f"{sample} stage=prepare"):
            torch.npu.synchronize(group.device)
            data = torch.ones(size // 2, dtype=torch.bfloat16, device=group.device)
        with _check_tp_stage(group, f"{sample} stage=all_reduce"):
            # Same GroupCoordinator path used by VocabParallelEmbedding.
            reduced = group.all_reduce(data)
            torch.npu.synchronize(group.device)
            if not (reduced == group.world_size).all().item():
                raise ValueError("Incorrect BF16 TP AllReduce sum")
        print(f"{sample} status=ok", flush=True)


@contextmanager
def keep_npu_ipc_tensors(named_tensors):
    """Pin imported storages through the device copy, including on loader errors."""
    if os.environ.get("SGLANG_NPU_IPC_SYNC") != "1":
        yield
        return
    group, _ = _tp_context()
    if group.device.type != "npu":
        yield
        return
    # A loader may consume or clear the input list. Flattened buckets are dicts.
    keepalive = tuple(
        named_tensors.values() if isinstance(named_tensors, dict) else named_tensors
    )
    try:
        yield
    finally:
        try:
            torch.npu.synchronize(group.device)
        except Exception as exc:
            raise RuntimeError(
                f"SGLANG_NPU_IPC_SYNC phase=before_release {_location(group)}"
            ) from exc
        finally:
            del keepalive
