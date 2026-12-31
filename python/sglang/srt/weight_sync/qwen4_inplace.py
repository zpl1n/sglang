"""Exclusive in-process TP4 -> (TP2, TP2) -> TP4 control transaction.

The scheduler loop stays on TP4. A single control RPC owns the transition
and the TP2 forwards, so ordinary batches cannot observe a transient layout.
Only small control records cross the CPU group. No tensor is serialized.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import torch

from .qwen4_tp_context import _graph_requested


def _build(scheduler):
    from .qwen4_tp_context import build_tp2_context
    from .qwen4_tp_runner import build_tp2_runner

    binding = build_tp2_context(scheduler)
    with binding.activate():
        runner = build_tp2_runner(scheduler, binding)
    return binding, runner


def _transfer(*args, **kwargs):
    from .qwen4_inplace_transfer import transfer_weights

    return transfer_weights(*args, **kwargs)


def _storage(model):
    from .qwen4_snapshot import _parameters

    # These addresses stay local to the scheduler. Never include them in RPCs.
    return tuple(
        (name, p.data_ptr(), tuple(p.shape), p.dtype, p.device)
        for name, p in _parameters(model).items()
    )


def _sync():
    torch.npu.synchronize()


# Keep the manifest/ready file namespaces disjoint from the verification probes.
_ONLINE_BASE = 1 << 62


def _check_ids(ids, vocab):
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 1024
        or any(type(i) is not int or not 0 <= i < vocab for i in ids)
    ):
        raise ValueError("Invalid text token IDs")


def _online_requests(params, vocab):
    target = params["target_tp"]
    payload = params["requests"]
    if (
        type(target) is not int
        or target not in (2, 4)
        or not isinstance(payload, str)
        or len(payload) > 65536
    ):
        raise ValueError("Invalid online TP layout or payload")
    requests = json.loads(payload)
    if not isinstance(requests, list) or len(requests) > 4 // target:
        raise ValueError("Expected at most one request per active PD pair")
    seen = set()
    for req in requests:
        if not isinstance(req, dict) or set(req) != {"rid", "ids", "budget"}:
            raise ValueError("Expected rid, ids and budget per PD request")
        rid = req["rid"]
        if (
            not isinstance(rid, str)
            or not 1 <= len(rid) <= 128
            or not rid.isascii()
            or not rid.isprintable()
            or not rid.strip()
            or rid in seen
            or type(req["budget"]) is not int
            or not 2 <= req["budget"] <= 16
        ):
            raise ValueError("Expected distinct request IDs and budgets of 2..16")
        seen.add(rid)
        _check_ids(req["ids"], vocab)
    return requests


def _check_request(manager, parallel, params):
    if os.environ.get("SGLANG_QWEN4_INPLACE_TP") != "1":
        raise ValueError("In-process TP switching is disabled")
    runner = manager.tp_worker.model_runner
    if (
        manager.scheduler is None
        or type(runner.model).__name__ != "Qwen4ExpForConditionalGeneration"
        or runner.dtype != torch.bfloat16
        or runner.model.quant_config is not None
        or runner.device != "npu"
        or parallel.tp_size != 4
        or parallel.pp_size != 1
        or parallel.attn_dcp_size != 1
        or parallel.attn_tp_size != 4
        or parallel.moe_tp_size != 4
        or parallel.num_dp_ranks != 1
        or manager.draft_worker is not None
    ):
        raise ValueError("Expected an isolated Qwen4 BF16 NPU TP4 scheduler")
    if (
        manager._session is not None
        or manager.offload_tags
        or not manager.is_fully_idle()
    ):
        raise RuntimeError("Drain requests and finish weight updates before switching")
    action = params.get("action")
    if _graph_requested():
        if action == "roundtrip":
            raise ValueError("Decode graphs require the paired PD driver")
        if action == "prepare":
            from .qwen4_tp_runner import _decode_backend

            _decode_backend(runner, parallel.tp_group)
    if action == "prepare" and set(params) == {"action"}:
        return None
    if action in ("pd", "pd_online"):
        fields = (
            {"requests", "target_tp"}
            if action == "pd_online"
            else {"input_ids", "kind"}
        )
        if set(params) != {"action", "sequence"} | fields:
            raise ValueError("Expected one exclusive PD step")
        if (
            os.getenv("SGLANG_QWEN4_PD_SIDE") not in ("regular", "fast")
            or not os.getenv("SGLANG_QWEN4_PD_ROOT")
            or not os.getenv("SGLANG_QWEN4_PD_VERSION")
            or type(params["sequence"]) is not int
            or not 0 <= params["sequence"] < _ONLINE_BASE
        ):
            raise ValueError("Invalid paired PD configuration")
        if action == "pd_online":
            return _online_requests(params, runner.model.config.vocab_size)
        if params["kind"] not in ("baseline", "verify", "warmup", "timed"):
            raise ValueError("Invalid paired PD stage")
    elif action != "roundtrip" or set(params) != {"action", "input_ids"}:
        raise ValueError("Expected prepare or roundtrip with input_ids")
    if not isinstance(params["input_ids"], str) or len(params["input_ids"]) > 32768:
        raise ValueError("Expected a token ID JSON string")
    ids = json.loads(params["input_ids"])
    _check_ids(ids, runner.model.config.vocab_size)
    return ids


def _phase(name, fn, gather):
    """Vote on local status before starting the next collective phase."""
    result = None
    error = None
    start = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:
        logging.getLogger(__name__).exception("TP change phase %s failed", name)
        error = f"{type(exc).__name__}: {exc}"
    rows = gather(
        {"error": error, "result": result, "seconds": time.perf_counter() - start}
    )
    failures = [f"rank {i}: {r['error']}" for i, r in enumerate(rows) if r["error"]]
    if failures:
        raise RuntimeError(f"{name}: " + " | ".join(failures))
    if len(rows) != 4:
        raise RuntimeError("Expected four TP participants")
    return rows


@dataclass
class InplaceTP:
    binding: Any = None
    tp2: Any = None
    storage: Any = None
    failed: bool = False
    rounds: int = 0
    pd_sequence: int = -1
    online_sequence: int = -1
    pd_kind: str = ""
    transport: Any = None
    strided: Any = None

    def run(self, manager, parallel, params, gather):
        if self.failed:
            raise RuntimeError("Discard this engine after an incomplete TP transition")
        # These entry checks finish on the original CPU group before any rank
        # can enter a new subgroup or begin mutating parameters.
        ids = None

        def validate():
            nonlocal ids
            ids = _check_request(manager, parallel, params)
            if params["action"] == "pd_online":
                if (
                    self.pd_sequence != 4
                    or self.pd_kind != "warmup"
                    or self.strided is None
                    or not self.strided.validated
                    or params["sequence"] != self.online_sequence + 1
                ):
                    raise ValueError(
                        "Expected verified, warmed strided PD and ordered online steps"
                    )
                # An empty queue command commits a new layout. A nonempty
                # command only dispatches on the currently committed layout.
                if bool(ids) != (params["target_tp"] == self.strided.next_tp):
                    raise ValueError("Switch and serve must be separate online steps")
                # Idle lanes skip subgroup forwards. Agree on the request
                # count and contents across the original four ranks first.
                return hashlib.sha256(
                    json.dumps(params, sort_keys=True).encode()
                ).hexdigest()
            if params["action"] == "pd":
                seq = params["sequence"]
                kind = params["kind"]
                if self.online_sequence >= 0 and (
                    kind != "verify" or (seq == 5 and self.strided.next_tp != 4)
                ):
                    raise ValueError(
                        "Restore TP4 before the final verification round trip"
                    )
                if (
                    seq != self.pd_sequence + 1
                    or (seq == 0) != (kind == "baseline")
                    or (seq in (1, 2) and kind != "verify")
                    or (seq > 0 and seq % 2 == 0 and kind != self.pd_kind)
                ):
                    raise ValueError(
                        "Expected baseline then verified, ordered PD round trips"
                    )
            elif self.pd_sequence >= 0:
                raise ValueError("Cannot mix standalone and paired PD operations")
            if (
                params["action"] == "roundtrip"
                and getattr(self.binding, "exchange_group", None) is not None
            ):
                raise ValueError("Strided subgroups require the paired PD driver")
            return self.tp2 is not None, _graph_requested()

        readiness = _phase("preflight", validate, gather)
        if any(r["result"] != readiness[0]["result"] for r in readiness):
            raise RuntimeError("Inconsistent TP preparation across ranks")
        if params["action"] != "prepare" and self.tp2 is None:
            raise RuntimeError("Call prepare once before timing TP changes")
        try:
            if params["action"] in ("pd", "pd_online"):
                return self._pd_request(manager, parallel, params, ids, gather)
            return self._run(manager, parallel, ids, gather)
        except Exception:
            # A partial copy must never be acknowledged as a usable version.
            self.failed = True
            raise

    def _pd_request(self, manager, parallel, params, ids, gather):
        from contextlib import nullcontext
        from pathlib import Path

        from .qwen4_pd_forward import make_transport, run_pd

        scheduler = manager.scheduler
        primary = manager.tp_worker.model_runner
        rank = parallel.tp_rank
        online = params["action"] == "pd_online"
        seq = params["sequence"] + (_ONLINE_BASE if online else 0)
        if online:
            kind = "serve" if ids else "switch"
            target = params["target_tp"]
        else:
            kind = params["kind"]
            target = 2 if seq % 2 else 4
        verify = kind == "verify"
        slot = os.environ["SGLANG_QWEN4_PD_SIDE"]
        root = Path(os.environ["SGLANG_QWEN4_PD_ROOT"])
        peer = "fast" if slot == "regular" else "regular"
        version = os.environ["SGLANG_QWEN4_PD_VERSION"]

        def prepare_endpoint():
            if self.transport is None:
                self.transport = make_transport(root, slot, rank, primary.gpu_id)
            _sync()

        def prepare_plan():
            from .qwen4_strided import StridedTransfer

            self.strided = StridedTransfer(
                primary.model,
                self.tp2.model,
                rank=rank,
                group=parallel.tp_group.device_group,
                exchange_group=self.binding.exchange_group,
            )
            _sync()

        def drain():
            # Invalidate request and KV slots as usual but keep the allocator
            # warm between waves of the exclusive online workload.
            if not manager.flush_cache(empty_cache=not online):
                raise RuntimeError("Could not drain the primary cache")
            _sync()

        def participant():
            if verify or seq == 0:
                if self.storage != (_storage(primary.model), _storage(self.tp2.model)):
                    raise RuntimeError("Resident storage changed")
            return dict(
                pid=os.getpid(),
                rank=rank,
                replica=self.binding.replica,
                local_rank=self.binding.rank,
            )

        def transfer():
            if self.strided is not None:
                stats = self.strided.run(8 // target, verify)
                _sync()
                return stats
            src, dst = (
                (primary.model, self.tp2.model)
                if target == 2
                else (self.tp2.model, primary.model)
            )
            stats = _transfer(
                src,
                dst,
                source_tp=8 // target,
                rank=rank,
                group=parallel.tp_group.device_group,
                verify=verify,
                verify_reference=verify and target == 4,
            )
            _sync()
            return stats

        def capture():
            # All TP4 ranks schedule their own TP2 capture in the same phase.
            # The outer vote uses the original TP4 group after leaving activate().
            with self.binding.activate():
                self.tp2.capture_decode(primary)
                _sync()

        def rendezvous():
            # Both TP groups must commit before the first request. Match the
            # prompt and version as well, even across independent Engines.
            if rank != 0:
                return
            record = json.dumps(
                [
                    seq,
                    kind,
                    version,
                    target,
                    self.strided is not None,
                    _graph_requested(),
                    ids,
                ]
            ).encode()
            key = hashlib.sha256(record).hexdigest()
            (root / f"ready-{slot}-{seq}-{key}").touch(exist_ok=False)
            deadline = time.monotonic() + 180
            while not (root / f"ready-{peer}-{seq}-{key}").is_file():
                if (root / "failed").exists() or time.monotonic() > deadline:
                    raise RuntimeError("PD peer failed to acknowledge the same layout")
                time.sleep(0.002)

        def serve():
            # Split one of the pairs in the opposite direction so two cards
            # on each engine change both the role and the shard layout.
            prefill = (slot == "regular") == (target == 4 or self.binding.replica == 1)
            request_ids, budget = ids, 4
            if online:
                lane = self.binding.replica if target == 2 else 0
                if lane >= len(ids):
                    return {"role": "idle"}
                req = ids[lane]
                request_ids, budget = req["ids"], req["budget"]
            runner = self.tp2.runner if target == 2 else primary
            # Only the untimed acceptance probes copy state back to the host.
            self.transport._checksum = verify or seq == 0
            with self.binding.activate() if target == 2 else nullcontext():
                result = run_pd(
                    runner,
                    request_ids,
                    self.transport,
                    budget=budget,
                    root=root,
                    sequence=seq,
                    rank=rank,
                    tp=target,
                    prefill=prefill,
                    version=version,
                )
                _sync()
            if online:
                result["rid"] = req["rid"]
            return result

        try:
            scheduler.feed_watchdog()
            _phase("drain", drain, gather)
            if seq == 0:
                _phase("register", prepare_endpoint, gather)
                if self.binding.exchange_group is not None:
                    _phase("transfer_plan", prepare_plan, gather)
            participants = _phase("storage", participant, gather)
            weights = (
                _phase("weights", transfer, gather) if seq and kind != "serve" else []
            )
            scheduler.feed_watchdog()
            if seq == 1 and _graph_requested():
                _phase("capture_tp2", capture, gather)
                scheduler.feed_watchdog()
            _phase("commit", rendezvous, gather)
            response = _phase("pd", serve, gather) if kind != "switch" else []
            if verify:
                _phase("validate_storage", participant, gather)
            if online:
                self.online_sequence = params["sequence"]
            else:
                self.pd_sequence = seq
                self.pd_kind = kind
            return dict(
                sequence=params["sequence"],
                tp=target,
                participants=participants,
                transfer=weights,
                pd=response,
            )
        except Exception:
            (root / "failed").touch()
            raise

    def _run(self, manager, parallel, ids, gather):
        tp4 = manager.tp_worker.model_runner.model
        rank = parallel.tp_rank
        scheduler = manager.scheduler

        def drain():
            if not manager.flush_cache():
                raise RuntimeError("Failed to invalidate the TP4 cache")
            _sync()

        def identity():
            if self.storage != (_storage(tp4), _storage(self.tp2.model)):
                raise RuntimeError("Resident parameter storage was replaced")
            return {
                "pid": os.getpid(),
                "rank": rank,
                "replica": self.binding.replica,
                "local_rank": self.binding.rank,
            }

        def prepare():
            if self.tp2 is None:
                self.binding, self.tp2 = _build(scheduler)
                self.storage = (_storage(tp4), _storage(self.tp2.model))
            _sync()
            return identity()

        _phase("drain", drain, gather)
        scheduler.feed_watchdog()
        if ids is None:
            return {"prepare": _phase("prepare", prepare, gather)}

        def transfer(source_tp):
            source, target = (
                (tp4, self.tp2.model) if source_tp == 4 else (self.tp2.model, tp4)
            )
            stats = _transfer(
                source,
                target,
                source_tp=source_tp,
                rank=rank,
                group=parallel.tp_group.device_group,
                verify=True,
                verify_reference=source_tp == 2,
            )
            _sync()
            return stats

        def generate():
            with self.binding.activate():
                tokens = self.tp2.generate(ids, max_new_tokens=4)
                _sync()
            if (
                not isinstance(tokens, list)
                or len(tokens) != 4
                or any(
                    type(t) is not int or not 0 <= t < tp4.config.vocab_size
                    for t in tokens
                )
            ):
                raise RuntimeError("Expected four TP2 greedy tokens")
            return tokens

        participants = _phase("storage", identity, gather)
        forward = _phase("tp4_to_tp2", lambda: transfer(4), gather)
        scheduler.feed_watchdog()
        generations = _phase("tp2_generate", generate, gather)
        if any(r["result"] != generations[0]["result"] for r in generations):
            raise RuntimeError("TP2 replicas returned different greedy tokens")
        scheduler.feed_watchdog()
        reverse = _phase("tp2_to_tp4", lambda: transfer(2), gather)
        after = _phase("storage", identity, gather)
        if [r["result"] for r in participants] != [r["result"] for r in after]:
            raise RuntimeError("Scheduler identity changed during TP transition")
        self.rounds += 1
        return {
            "round": self.rounds,
            "participants": after,
            "tp4_to_tp2": forward,
            "tp2_generate": generations,
            "tp2_to_tp4": reverse,
        }
