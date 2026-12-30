"""Exclusive in-process TP4 -> (TP2, TP2) -> TP4 control transaction.

The scheduler loop stays on TP4. A single control RPC owns the transition
and the TP2 forwards, so ordinary batches cannot observe a transient layout.
Only small control records cross the CPU group. No tensor is serialized.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import torch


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
    if action == "prepare" and set(params) == {"action"}:
        return None
    if action == "pd":
        if set(params) != {"action", "input_ids", "sequence", "kind"}:
            raise ValueError("Expected one exclusive PD step")
        if (
            os.getenv("SGLANG_QWEN4_PD_SIDE") not in ("regular", "fast")
            or not os.getenv("SGLANG_QWEN4_PD_ROOT")
            or not os.getenv("SGLANG_QWEN4_PD_VERSION")
            or type(params["sequence"]) is not int
            or params["sequence"] < 0
            or params["kind"] not in ("baseline", "verify", "warmup", "timed")
        ):
            raise ValueError("Invalid paired PD configuration")
    elif action != "roundtrip" or set(params) != {"action", "input_ids"}:
        raise ValueError("Expected prepare or roundtrip with input_ids")
    if not isinstance(params["input_ids"], str) or len(params["input_ids"]) > 32768:
        raise ValueError("Expected a token ID JSON string")
    ids = json.loads(params["input_ids"])
    vocab = runner.model.config.vocab_size
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 1024
        or any(type(i) is not int or not 0 <= i < vocab for i in ids)
    ):
        raise ValueError("Invalid text token IDs")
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
            if params["action"] == "pd":
                seq = params["sequence"]
                kind = params["kind"]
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
            return self.tp2 is not None

        readiness = _phase("preflight", validate, gather)
        if any(r["result"] != readiness[0]["result"] for r in readiness):
            raise RuntimeError("Inconsistent TP preparation across ranks")
        if params["action"] in ("roundtrip", "pd") and self.tp2 is None:
            raise RuntimeError("Call prepare once before timing TP changes")
        try:
            if params["action"] == "pd":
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
        seq = params["sequence"]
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
            if not manager.flush_cache():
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

        def rendezvous():
            # Both TP groups must commit before the first request. Match the
            # prompt and version as well, even across independent Engines.
            if rank != 0:
                return
            import hashlib

            record = json.dumps(
                [seq, kind, version, target, self.strided is not None, ids]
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
            runner = self.tp2.runner if target == 2 else primary
            # Only the untimed acceptance probes copy state back to the host.
            self.transport._checksum = verify or seq == 0
            with self.binding.activate() if target == 2 else nullcontext():
                result = run_pd(
                    runner,
                    ids,
                    self.transport,
                    root=root,
                    sequence=seq,
                    rank=rank,
                    tp=target,
                    prefill=prefill,
                    version=version,
                )
                _sync()
            return result

        try:
            scheduler.feed_watchdog()
            _phase("drain", drain, gather)
            if seq == 0:
                _phase("register", prepare_endpoint, gather)
                if self.binding.exchange_group is not None:
                    _phase("transfer_plan", prepare_plan, gather)
            participants = _phase("storage", participant, gather)
            weights = _phase("weights", transfer, gather) if seq else []
            scheduler.feed_watchdog()
            _phase("commit", rendezvous, gather)
            response = _phase("pd", serve, gather)
            if verify:
                _phase("validate_storage", participant, gather)
            self.pd_sequence = seq
            self.pd_kind = kind
            return dict(
                sequence=seq,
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
