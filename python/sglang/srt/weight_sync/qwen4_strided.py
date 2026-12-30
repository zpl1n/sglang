"""Static Qwen4 TP4 <-> interleaved TP2 transfers on one idle TP4 engine.

The embedded replicas are [0, 2] and [1, 3]. Physical rank r thus owns
TP2 shard r//2. It can recover its TP4 slice from *its own* TP2 weights.
For the opposite direction the only missing data is on rank r^1. The
exchange group is independent of the group used for TP2 inference.
"""

import hashlib
import json
from dataclasses import dataclass
from time import perf_counter

import torch
import torch.distributed as dist

from .qwen4_inplace_transfer import (
    _CHUNK_BYTES,
    _aligned,
    _buckets,
    _check_replicas,
    _coordinated,
    _destinations,
    _pack,
    _plan,
)
from .qwen4_reshard import same_bits
from .qwen4_snapshot import _refresh


@dataclass
class _Batch:
    send: torch.Tensor
    recv: torch.Tensor
    pack: list
    scatter: list
    payload: int


def _local_pairs(plan, source_tp, rank):
    """Replicated TP4 segments or the entire reverse layout. Views only."""
    local = rank if source_tp == 4 else rank // 2
    for name, segments in plan:
        for copies, send, writes in segments:
            if source_tp == 4 and copies == 1:
                continue
            for owner, part, dst in writes:
                if not owner <= local < owner + copies:
                    raise ValueError(f"{name}: target slice is not local")
                yield dst, send[part]


def _exchange_batches(plan, rank, slots, capacity):
    sharded = [(name, [s for s in segments if s[0] == 1]) for name, segments in plan]
    for i, (_, dtype, count, pieces) in enumerate(_buckets(sharded, capacity)):
        buf = slots[i % 2]
        src = buf[:capacity].view(dtype)[:count]
        stride = _aligned(src.nbytes)
        send = buf[:stride].view(torch.int32)
        recv = buf[capacity : capacity + 2 * stride].view(torch.int32)
        gathered = recv.view(2, -1).view(dtype)[:, :count]
        pack, scatter = [], []
        for name, offset, length, parts, outputs in pieces:
            if len(parts) != 1:
                raise ValueError(f"{name}: expected one TP4 shard")
            part = parts[0]
            pack.append((src.narrow(0, offset, length).view_as(part), part))
            for owner, k, dst in outputs:
                if owner // 2 != rank // 2 or k:
                    raise ValueError(f"{name}: TP4 owner outside neighboring pair")
                scatter.append(
                    (dst, gathered[owner % 2].narrow(0, offset, length).view_as(dst))
                )
        yield _Batch(send, recv, pack, scatter, src.nbytes)


def _copy(pairs):
    for dst, src in pairs:
        dst.copy_(src)


def _pipeline(batches, group):
    # Enqueue gather i *before* fencing gather i-1. Packing and scattering
    # use one producer stream. HCCL waits for the pack, and Work.wait puts
    # the completion dependency back on that same stream before consuming.
    # Slot i%2 is not reused until its previous scatter has been enqueued.
    pending = None
    failure = None
    for batch in batches:
        try:
            _copy(batch.pack)
            if batch.send.nbytes > batch.payload:
                batch.send.view(torch.uint8)[batch.payload :].zero_()
        except Exception as exc:
            # Preserve the collective schedule so the other worker can leave
            # its matching gather. The phase vote rejects the whole layout.
            failure = failure or exc
            batch.send.zero_()
        handle = dist.all_gather_into_tensor(
            batch.recv, batch.send, group=group, async_op=True
        )
        if pending is not None:
            previous, work = pending
            work.wait()
            try:
                _copy(previous.scatter)
            except Exception as exc:
                failure = failure or exc
        pending = batch, handle
    if pending is not None:
        batch, work = pending
        work.wait()
        _copy(batch.scatter)
    if failure is not None:
        raise RuntimeError("Failed to pack or scatter TP weights") from failure


class StridedTransfer:
    """Private to a pair of immutable, resident models in an exclusive PD session."""

    @torch.no_grad()
    def __init__(
        self, tp4, tp2, *, rank, group, exchange_group, bucket_bytes=_CHUNK_BYTES
    ):
        self.models = {4: tp4, 2: tp2}
        self.rank = rank
        self.group = group
        self.pair = exchange_group
        device = next(tp4.parameters()).device
        self.flag = torch.zeros(1, dtype=torch.int32, device=device)
        with _coordinated(group, self.flag, "strided plan"):
            if (
                type(bucket_bytes) is not int
                or bucket_bytes < 16
                or bucket_bytes % 8
                or dist.get_world_size(group) != 4
                or dist.get_rank(group) != rank
                or dist.get_world_size(exchange_group) != 2
                or dist.get_rank(exchange_group) != rank % 2
            ):
                raise ValueError("Invalid TP4 or adjacent pair configuration")
            self.capacity = _aligned(bucket_bytes)
            self.plans = {}
            self.written = {}
            self.local = {}
            specs = []
            for source_tp, logical_dst in ((4, rank // 2), (2, rank)):
                plan, spec, nbytes = _plan(
                    self.models[source_tp],
                    self.models[8 // source_tp],
                    source_tp,
                    logical_dst,
                    device,
                )
                self.plans[source_tp] = plan
                self.written[source_tp] = nbytes
                self.local[source_tp] = list(_local_pairs(plan, source_tp, rank))
                specs.append(spec)
            self.slots = torch.zeros(
                (2, 3 * self.capacity), dtype=torch.uint8, device=device
            )
            self.batches = list(
                _exchange_batches(self.plans[4], rank, self.slots, self.capacity)
            )
            self.payload = sum(b.payload for b in self.batches)
            self.wire = sum(b.send.nbytes for b in self.batches)
            for tp in (4, 2):
                planned = sum(dst.nbytes for dst, _ in self.local[tp])
                if tp == 4:
                    planned += sum(
                        dst.nbytes for b in self.batches for dst, _ in b.scatter
                    )
                if self.written[tp] != planned:
                    raise ValueError("Incomplete strided target coverage")
            manifest = (self.capacity, specs, [b.send.nbytes for b in self.batches])
            digest = hashlib.sha256(
                json.dumps(manifest, sort_keys=True).encode()
            ).digest()
            data = torch.tensor(list(digest) + [rank], device=device, dtype=torch.int32)
            peers = torch.empty(2 * data.numel(), device=device, dtype=data.dtype)
        dist.all_gather_into_tensor(peers, data, group=self.pair)
        with _coordinated(group, self.flag, "strided agreement"):
            for i, peer in enumerate(peers.chunk(2)):
                if (
                    not torch.equal(peer[:-1], data[:-1])
                    or peer[-1].item() != rank // 2 * 2 + i
                ):
                    raise ValueError("Pair must consist of adjacent matching shards")
        self.next_tp = 4
        self.validated = False

    def _audit(self, source_tp):
        """Compare against the canonical four-rank result outside timed steps.

        The forward audit checks the newly written TP2 destination. The
        reverse audit checks the old TP4 reference before any overwrite.
        """
        buf = self.slots.view(-1)
        count = 0
        for copies, dtype, n, pieces in _buckets(self.plans[source_tp], self.capacity):
            with _coordinated(self.group, self.flag, "audit pack"):
                outgoing = buf[: self.capacity].view(dtype)[:n]
                _pack(outgoing, pieces)
                stride = _aligned(outgoing.nbytes)
                if stride > outgoing.nbytes:
                    buf[outgoing.nbytes : stride].zero_()
                send = buf[:stride].view(torch.int32)
                recv = buf[self.capacity : self.capacity + 4 * stride].view(torch.int32)
            dist.all_gather_into_tensor(recv, send, group=self.group)
            count += stride
            with _coordinated(self.group, self.flag, "audit comparison"):
                values = recv.view(4, -1).view(dtype)[:, :n]
                if source_tp == 2:
                    # Canonical order is TP2 shards 0,1 of replica A, then B.
                    values = [values[i] for i in (0, 2, 1, 3)]
                _check_replicas(values, source_tp, copies, pieces[0][0])
                for name, dst, expected in _destinations(values, pieces):
                    if not same_bits(dst, expected):
                        raise ValueError(f"{name}: strided target/reference mismatch")
        return count

    @torch.no_grad()
    def run(self, source_tp, verify):
        start = perf_counter()
        if source_tp != self.next_tp or not (verify or self.validated):
            raise RuntimeError(
                "Require verified strided TP4/TP2 round trip before timing"
            )
        forward = source_tp == 4
        audit_bytes = 0
        if verify and not forward:
            audit_bytes = self._audit(source_tp)
        with _coordinated(self.group, self.flag, "strided transfer"):
            if forward:
                _pipeline(self.batches, self.pair)
            _copy(self.local[source_tp])
            if verify and not forward:
                for dst, src in self.local[source_tp]:
                    if not same_bits(dst, src):
                        raise ValueError("Local TP4 readback mismatch")
            _refresh(self.models[8 // source_tp])
        if verify and forward:
            audit_bytes = self._audit(source_tp)
        self.next_tp = 8 // source_tp
        if verify and not forward:
            self.validated = True
        return dict(
            source_tp=source_tp,
            target_tp=8 // source_tp,
            target_rank=self.rank // 2 if forward else self.rank,
            param_count=len(self.plans[source_tp]),
            bytes_written=self.written[source_tp],
            gather_calls=len(self.batches) if forward else 0,
            gather_bytes=self.payload if forward else 0,
            wire_bytes=self.wire if forward else 0,
            audit_wire_bytes=audit_bytes,
            bucket_bytes=self.capacity,
            strided=True,
            pipelined=forward,
            verify=verify,
            verify_reference=verify and not forward,
            elapsed_s=perf_counter() - start,
        )
