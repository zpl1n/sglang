"""Transfer Qwen4 BF16 weights between idle resident TP4 and TP2 models.

All four workers must use their original TP4 process group. Physical ranks
[0, 1] and [2, 3] hold the two TP2 replicas. A failed target must not serve.
No parameter is moved to host memory and no parameter storage is replaced.
"""

import hashlib
import itertools
import json
import math
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist

from .qwen4_reshard import _layout, same_bits
from .qwen4_snapshot import _config, _parameters, _refresh

# At most one send buffer and four receives, including for the PLE tables.
_CHUNK_BYTES = 128 * 1024**2
_WIRE_ALIGNMENT = 512
_DTYPES = (torch.bfloat16, torch.float32, torch.int32, torch.int64)


@contextmanager
def _coordinated(group, flag, where):
    """Turn local Python errors into a group failure before the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    flag.fill_(int(error is not None))
    dist.all_reduce(flag, group=group)
    if flag.item():
        detail = str(error) if error is not None else "another rank failed"
        raise RuntimeError(f"Qwen4 transfer {where}: {detail}") from error


def _slices(shape, limit):
    """Slice along the outer dimensions first, even if one row exceeds limit."""
    steps = list(shape)
    size = math.prod(shape)
    for axis, width in enumerate(shape):
        if size <= limit:
            break
        size //= width
        steps[axis] = max(1, limit // size)
        size *= steps[axis]
    starts = [range(0, n, step) for n, step in zip(shape, steps, strict=False)]
    for offsets in itertools.product(*starts):
        yield tuple(slice(i, i + step) for i, step in zip(offsets, steps, strict=True))


def _segments(name, source, target, source_tp, target_tp, target_rank, config):
    """Plan one segment at a time in the same packed order as the CPU oracle."""
    source_axis, src = _layout(name, source.shape, source_tp, config)
    target_axis, dst = _layout(name, target.shape, target_tp, config)
    if source_axis != target_axis or len(src) != len(dst):
        raise ValueError(f"{name}: incompatible layouts")
    axis = source_axis
    if axis is None:
        if source.shape != target.shape:
            raise ValueError(f"{name}: mismatched replicated shape")
        if not source.ndim:
            source, target = source.view(1), target.view(1)
        axis = 0
        src = [(source.size(0), source_tp)]
        dst = [(target.size(0), target_tp)]
    if (
        source.shape[:axis] != target.shape[:axis]
        or source.shape[axis + 1 :] != target.shape[axis + 1 :]
    ):
        raise ValueError(f"{name}: non-sharded dimensions differ")

    src_offset = dst_offset = 0
    for (sw, sc), (dw, dc) in zip(src, dst, strict=True):
        # A unit is the smallest slice common to both layouts. A KV segment
        # can have different replication counts on the two sides.
        unit = min(sw, dw)
        if (
            unit <= 0
            or sw % unit
            or dw % unit
            or source_tp % sc
            or target_tp % dc
            or sw * (source_tp // sc) != dw * (target_tp // dc)
        ):
            raise ValueError(f"{name}: incompatible shard widths")
        send = [source.narrow(axis, src_offset + i, unit) for i in range(0, sw, unit)]
        writes = []
        for i in range(dw // unit):
            index = (target_rank // dc) * (dw // unit) + i
            owner, part = divmod(index, len(send))
            view = target.narrow(axis, dst_offset + i * unit, unit)
            writes.append((owner * sc, part, view))
        yield sc, send, writes
        src_offset += sw
        dst_offset += dw
    if src_offset != source.size(axis) or dst_offset != target.size(axis):
        raise ValueError(f"{name}: incomplete packed layout")


def _plan(source_model, target_model, source_tp, rank, device):
    source = _parameters(source_model)
    target = _parameters(target_model)
    if not source or source.keys() != target.keys():
        raise ValueError("parameter inventory mismatch")
    config = _config(source_model, source)
    if config != _config(target_model, target):
        raise ValueError("incompatible Qwen4 configurations")
    target_tp = 8 // source_tp
    specs, plan = [], []
    for name in sorted(source):
        left, right = source[name], target[name]
        if (
            not left.numel()
            or not right.numel()
            or left.device != device
            or right.device != device
            or left.dtype not in _DTYPES
            or left.dtype != right.dtype
            or left.data_ptr() == right.data_ptr()
        ):
            raise ValueError(f"{name}: invalid source or target storage")
        segments = list(
            _segments(name, left, right, source_tp, target_tp, rank % target_tp, config)
        )
        plan.append((name, segments))
        specs.append((name, str(left.dtype), left.shape, right.shape))
    return plan, (config, specs), sum(p.nbytes for p in target.values())


def _aligned(nbytes):
    return (nbytes + _WIRE_ALIGNMENT - 1) // _WIRE_ALIGNMENT * _WIRE_ALIGNMENT


def _buckets(plan, bucket_bytes):
    """Coalesce compatible pieces in a deterministic, rank-independent order.

    Grouping by replication allows one source check per packed buffer, even
    when the original parameter contains both replicated and sharded slices.
    Keeping one dtype per bucket avoids alignment padding and its undefined bits.
    """
    groups = {}
    for name, segments in plan:
        for copies, send, writes in segments:
            groups.setdefault((copies, send[0].dtype), []).append((name, send, writes))

    for (copies, dtype), segments in groups.items():
        count, pieces = 0, []
        for name, send, writes in segments:
            first = send[0]
            limit = bucket_bytes // first.element_size()
            for index in _slices(first.shape, limit // len(send)):
                parts = [s[index] for s in send]
                length = parts[0].numel() * len(parts)
                if count + length > limit:
                    yield copies, dtype, count, pieces
                    count, pieces = 0, []
                outputs = [(r, p, dst[index]) for r, p, dst in writes]
                pieces.append((name, count, length, parts, outputs))
                count += length
        if pieces:
            yield copies, dtype, count, pieces


def _pack(outgoing, pieces):
    for _, offset, length, parts, _ in pieces:
        packed = outgoing.narrow(0, offset, length).view(len(parts), *parts[0].shape)
        for i, part in enumerate(parts):
            packed[i].copy_(part)


def _destinations(gathered, pieces):
    for name, offset, length, parts, outputs in pieces:
        # Keep each rank's stride. Reshaping across ranks would materialize
        # an extra contiguous copy of a non-contiguous slice on the NPU.
        for rank, part, target in outputs:
            values = gathered[rank].narrow(0, offset, length)
            yield name, target, values.view(len(parts), *target.shape)[part]


def _check_replicas(gathered, source_tp, copies, name):
    for r in range(4):
        owner = (r % source_tp) // copies * copies
        if r != owner and not same_bits(gathered[owner], gathered[r]):
            raise ValueError(f"{name}: replica mismatch at source rank {r}")


@torch.no_grad()
def transfer_weights(
    source_model,
    target_model,
    *,
    source_tp,
    rank,
    group,
    verify=True,
    verify_reference=False,
    bucket_bytes=None,
):
    """Collectively write directly into a second model on each physical device.

    verify checks the bytes read back from each destination. verify_reference
    additionally checks the existing destination *before* overwriting each tile,
    for round trips back to an unchanged reference. Neither option disables
    mandatory, bucket-level source replica checks. For the fast path use
    verify=False and verify_reference=False. The scratch allocation is five
    times the aligned bucket capacity. Gloo is supported for CPU testing.
    """
    start = time.perf_counter()
    if dist.get_world_size(group) != 4:
        raise ValueError("Expected a four-rank TP4 group")
    backend = dist.get_backend(group)
    if backend == "hccl":
        device = torch.device("npu", torch.npu.current_device())
    elif backend == "gloo":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported transfer backend {backend}")
    flag = torch.zeros(1, dtype=torch.int32, device=device)
    with _coordinated(group, flag, "preflight"):
        if type(source_tp) is not int or source_tp not in (2, 4):
            raise ValueError("Expected TP4 or TP2 source")
        if type(rank) is not int or rank != dist.get_rank(group):
            raise ValueError("Physical rank must match the TP4 group rank")
        if type(verify) is not bool or type(verify_reference) is not bool:
            raise ValueError("Verification options must be boolean")
        if bucket_bytes is None:
            bucket_bytes = _CHUNK_BYTES
        if type(bucket_bytes) is not int or bucket_bytes < 16 or bucket_bytes % 8:
            raise ValueError("Expected a bucket size >= 16 bytes aligned to 8 bytes")
        plan, specs, nbytes = _plan(source_model, target_model, source_tp, rank, device)
        buckets = list(_buckets(plan, bucket_bytes))
        # Every worker must use the same sequence of collective sizes and checks.
        manifest = (source_tp, verify, verify_reference, bucket_bytes, specs)
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).digest()
        local = torch.tensor(list(digest), dtype=torch.int32, device=device)
        all_digests = torch.empty(4 * local.numel(), dtype=local.dtype, device=device)
        capacity = _aligned(bucket_bytes)
        workspace = torch.empty(5 * capacity, dtype=torch.uint8, device=device)
    dist.all_gather_into_tensor(all_digests, local, group=group)
    if not all(torch.equal(local, d) for d in all_digests.chunk(4)):
        raise ValueError("Inconsistent Qwen4 transfer plans across TP4 ranks")

    calls = payload = wire_bytes = 0
    for copies, dtype, count, pieces in buckets:
        label = pieces[0][0]
        with _coordinated(group, flag, f"packing bucket starting at {label}"):
            outgoing = workspace[:capacity].view(dtype)[:count]
            _pack(outgoing, pieces)
            # Use one aligned byte stride per sender, including the final
            # short bucket. HCCL transports the bits without dtype conversion.
            stride = _aligned(outgoing.nbytes)
            if stride > outgoing.nbytes:
                workspace[outgoing.nbytes : stride].zero_()
            send = workspace[:stride].view(torch.int32)
            recv = workspace[capacity : capacity + 4 * stride].view(torch.int32)
            gathered = recv.view(4, -1).view(dtype)[:, :count]
        dist.all_gather_into_tensor(recv, send, group=group)
        calls += 1
        payload += outgoing.nbytes
        wire_bytes += stride
        if source_tp == 2 or copies > 1 or verify_reference:
            with _coordinated(group, flag, f"checking bucket starting at {label}"):
                _check_replicas(gathered, source_tp, copies, label)
                if verify_reference:
                    for name, dst, data in _destinations(gathered, pieces):
                        if not same_bits(dst, data):
                            raise ValueError(f"{name}: reference mismatch")
        with _coordinated(group, flag, f"writing bucket starting at {label}"):
            for name, dst, data in _destinations(gathered, pieces):
                dst.copy_(data)
                if verify and not same_bits(dst, data):
                    raise ValueError(f"{name}: target readback mismatch")

    with _coordinated(group, flag, "refresh"):
        _refresh(target_model)
    return {
        "source_tp": source_tp,
        "target_tp": 8 // source_tp,
        "target_rank": rank % (8 // source_tp),
        "param_count": len(plan),
        "bytes_written": nbytes,
        "gather_calls": calls,
        "gather_bytes": payload,
        "wire_bytes": wire_bytes,
        "bucket_bytes": bucket_bytes,
        "verify": verify,
        "verify_reference": verify_reference,
        "elapsed_s": time.perf_counter() - start,
    }
