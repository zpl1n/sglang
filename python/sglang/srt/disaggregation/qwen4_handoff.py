"""Single-flight, same-host Qwen4 TP2 handoff between two mixed engines."""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

KEY = "qwen4_handoff"
ROOT_ENV = "SGLANG_QWEN4_HANDOFF_DIR"
SLOT_ENV = "SGLANG_QWEN4_HANDOFF_SLOT"
logger = logging.getLogger(__name__)


def validate_handoff(params, *, enabled, standalone, budget, version):
    from sglang.srt.sampling.qwen4_replay import validate_greedy

    if not enabled or not standalone:
        raise ValueError("State handoff requires an enabled standalone Qwen4 engine")
    validate_greedy(params)
    item = params.custom_params[KEY]
    if (
        not isinstance(item, dict)
        or set(item) != {"id", "op", "version"}
        or not isinstance(item["id"], str)
        or not re.fullmatch("[0-9a-f]{32}", item["id"])
        or item["op"] not in ("export", "resume")
        or not isinstance(item["version"], str)
        or item["version"] in ("default", "None")
        or not item["version"].strip()
        or item["version"] != str(version)
        or type(params.max_new_tokens) is not int
        or not 1 <= params.max_new_tokens <= budget
    ):
        raise ValueError(
            "Invalid state handoff ID, operation, weight version or budget"
        )


def _item(req):
    return (req.sampling_params.custom_params or {}).get(KEY)


def _digest(tokens):
    return hashlib.sha256(json.dumps([int(t) for t in tokens]).encode()).hexdigest()


def _publish(path, data):
    # Atomic and create-only. Readers never see partial manifests or overwritten IDs.
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as stream:
        json.dump(data, stream, allow_nan=False)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def _version():
    from sglang.srt.runtime_context import get_serving

    return str(get_serving().weight_version)


def init_handoff(scheduler):
    if not os.getenv(ROOT_ENV):
        return None
    from sglang.srt.runtime_context import get_device, get_parallel

    from .qwen4_transfer import Qwen4Transfer

    root = Path(os.environ[ROOT_ENV])
    slot = os.environ[SLOT_ENV]
    if (
        slot not in ("regular", "fast")
        or get_parallel().tp_size != 2
        or get_parallel().pp_size != 1
        or get_parallel().dp_size != 1
        or not scheduler.disable_radix_cache
        or scheduler.request_retirer.release_observer is not None
        or not root.is_absolute()
        or not root.is_dir()
        or root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or root.stat().st_mode & 0o077
    ):
        raise ValueError(
            "Expected an isolated TP2 engine and a private handoff directory"
        )
    rank = get_parallel().tp_rank
    transport = Qwen4Transfer(root, slot, rank, get_device().gpu_id)
    controller = Handoff(scheduler, root, slot, rank, transport)
    scheduler.request_retirer.release_observer = controller.release
    return controller


class Handoff:
    def __init__(self, scheduler, root, slot, rank, transport):
        self.scheduler = scheduler
        self.root = root
        self.slot = slot
        self.rank = rank
        self.transport = transport
        self.pending = None
        self.active = {}

    def _path(self, key, kind, rank=None):
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Invalid handoff ID")
        return self.root / f"{key}.{self.rank if rank is None else rank}.{kind}.json"

    def _export(self, req, item):
        from .qwen4_state import export_qwen4_state

        start = time.perf_counter()
        key = item["id"]
        if self.pending is not None:
            target_rid = None
            for rank in range(2):
                path = self._path(self.pending, "ack", rank)
                if not path.exists():
                    raise RuntimeError("Previous snapshot is still in flight")
                ack = json.loads(path.read_text())
                old = json.loads(self._path(self.pending, "ready", rank).read_text())
                if (
                    ack["id"] != self.pending
                    or ack["rank"] != rank
                    or ack["source_rid"] != old["source_rid"]
                    or ack["version"] != old["version"]
                    or (rank and target_rid != ack["target_rid"])
                ):
                    raise ValueError("Mismatched rank acknowledgement")
                target_rid = ack["target_rid"]
        if self._path(key, "ready").exists():
            raise ValueError("Snapshot ID already used")
        tokens = list(req.origin_input_ids) + list(req.output_ids)
        length = len(tokens) - 1
        if not req.kv.holds_kv or req.kv.kv_committed_len != length:
            raise RuntimeError(
                f"Committed KV length {req.kv.kv_committed_len} != {length}"
            )
        allocator = self.scheduler.token_to_kv_pool_allocator
        pool = self.scheduler.req_to_token_pool
        row = req.kv.req_pool_idx
        state_slot = allocator.state_ids(pool.state_sub_pool).ids(
            pool.req_index_to_mamba_index_mapping[row]
        )
        state = export_qwen4_state(
            allocator.get_kvcache(), pool.req_to_token[row, :length], row, state_slot
        )
        self.pending = key  # Quarantine staging even on a partial or failed transfer.
        meta = self.transport.send(state)
        _publish(
            self._path(key, "ready"),
            dict(
                id=key,
                source=self.slot,
                rank=self.rank,
                version=item["version"],
                prefix_sha256=_digest(tokens),
                committed_tokens=length,
                source_rid=req.rid,
                transport=meta,
                export_ms=(time.perf_counter() - start) * 1000,
            ),
        )

    def _restore(self, req, item, kv_pool, token_indices, req_pool_idx, mamba_pool_idx):
        import torch

        from .qwen4_state import import_qwen4_state

        start = time.perf_counter()
        key = item["id"]
        digest = _digest(req.origin_input_ids)
        source_rid = None
        for rank in range(2):
            record = json.loads(self._path(key, "ready", rank).read_text())
            if (
                record["id"] != key
                or record["rank"] != rank
                or (rank and record["source_rid"] != source_rid)
                or record["source"] != ("fast" if self.slot == "regular" else "regular")
                or record["version"] != item["version"]
                or item["version"] != _version()
                or record["prefix_sha256"] != digest
                or record["committed_tokens"] != len(token_indices)
            ):
                raise ValueError(
                    "Invalid handoff source, weight version or token history"
                )
            source_rid = record["source_rid"]
            if rank == self.rank:
                local = record
        _publish(self._path(key, "claim"), {"rid": req.rid})
        meta = local["transport"]
        state = self.transport.receive(meta)
        import_qwen4_state(kv_pool, token_indices, req_pool_idx, mamba_pool_idx, state)
        torch.npu.synchronize()
        self.active[req.rid] = dict(
            id=key,
            source=local["source"],
            target=self.slot,
            rank=self.rank,
            source_rid=local["source_rid"],
            target_rid=req.rid,
            version=item["version"],
            committed_tokens=len(token_indices),
            nbytes=meta["nbytes"],
            checksum_verified=bool(meta.get("sha256")),
            transfer_ms=meta["transfer_ms"],
            export_ms=local["export_ms"],
            import_ms=(time.perf_counter() - start) * 1000,
            prefill_steps=0,
            decode_steps=0,
        )

    def waiting(self):
        return next(
            (
                req
                for req in self.scheduler.waiting_queue
                if (item := _item(req)) and item["op"] == "resume"
            ),
            None,
        )

    def admit(self, running_batch, req):
        from .qwen4_resume import resume_for_decode

        if not running_batch.is_empty():
            return running_batch
        try:
            return resume_for_decode(
                self.scheduler,
                running_batch,
                req,
                lambda *args: self._restore(req, _item(req), *args),
            )
        except Exception:
            logger.exception("Qwen4 state restore rejected")
            self.active.pop(req.rid, None)
            self.scheduler._abort_unavailable(req, message="Qwen4 state restore failed")
            return running_batch

    def record(self, batch):
        for req in batch.reqs:
            if (entry := self.active.get(req.rid)) is not None:
                entry[
                    "decode_steps"
                    if batch.forward_mode.is_decode()
                    else "prefill_steps"
                ] += 1

    def release(self, req):
        item = _item(req)
        if not item:
            return
        from sglang.srt.managers.req import FINISH_LENGTH

        entry = self.active.pop(req.rid, None)
        if (
            not isinstance(req.finished_reason, FINISH_LENGTH)
            or getattr(req, "weight_version_events", None)
            or item["version"] != _version()
            or len(req.output_ids) != req.sampling_params.max_new_tokens
        ):
            return
        try:
            if item["op"] == "export":
                self._export(req, item)
            elif (
                entry
                and entry["prefill_steps"] == 0
                and entry["decode_steps"] == len(req.output_ids)
            ):
                _publish(self._path(item["id"], "ack"), entry)
        except Exception:
            logger.exception("Qwen4 state transfer failed")
            path = self._path(item["id"], "failed")
            if not path.exists():
                _publish(path, {"rid": req.rid})
