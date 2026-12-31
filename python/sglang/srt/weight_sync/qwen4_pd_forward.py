"""Exclusive Qwen4 P/D forwards on a resident TP4 or embedded TP2 runner.

The controller owns both engines and waits for all ranks before reusing
a transfer buffer. Each physical rank pair keeps its own Mooncake endpoint
throughout the run. Only the completion manifest travels through the host.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from ..disaggregation.qwen4_handoff import _digest, _publish
from ..disaggregation.qwen4_state import export_qwen4_state, import_qwen4_state
from ..disaggregation.qwen4_transfer import Qwen4Transfer
from .qwen4_tp_context import _graph_requested, _partitions
from .qwen4_tp_runner import _forward, _prompt_batch

_TIMEOUT_S = 180.0


def _check_root(root, rank):
    if (
        not root.is_absolute()
        or not root.is_dir()
        or root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or root.stat().st_mode & 0o077
        or type(rank) is not int
        or rank not in range(4)
    ):
        raise ValueError("Expected a private transfer directory and physical rank 0..3")


def make_transport(root: Path, slot: str, rank: int, gpu_id: int) -> Qwen4Transfer:
    _check_root(root, rank)
    pair, local = divmod(rank, 2)
    return Qwen4Transfer(root / f"pair-{pair}", slot, local, gpu_id)


def _graph_hits(replays, steps):
    hits = sum(value is True for value in replays)
    if _graph_requested() and hits != steps:
        raise RuntimeError(f"Decode graph fallback: replayed {hits}/{steps} steps")
    return hits


def _locations(runner, batch):
    pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    row = batch.reqs[0].kv.req_pool_idx
    state = allocator.state_ids(pool.state_sub_pool).ids(
        pool.req_index_to_mamba_index_mapping[row]
    )
    return allocator.get_kvcache(), batch.out_cache_loc, row, state


def _wait(path, failed):
    deadline = time.monotonic() + _TIMEOUT_S
    while True:
        if failed.exists():
            raise RuntimeError("The peer failed its PD forward")
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for Qwen4 prefill state"
                ) from None
            time.sleep(0.002)


def _restore(runner, batch, transport, path, failed, header):
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.model_executor.forward_mode import ForwardMode

    manifest = _wait(path, failed)
    token = manifest["first"]
    if (
        manifest["header"] != header
        or type(token) is not int
        or not 0 <= token < runner.model.config.vocab_size
    ):
        raise ValueError("Mismatched Qwen4 prefill manifest or first token")
    meta = manifest["transport"]
    # This batch has allocated empty prompt slots but has run no forward.
    # Finish deferred row resets before restoring the GDN/PLE and QSA slots.
    kv_storage_of(
        runner.req_to_token_pool, runner.token_to_kv_pool_allocator
    ).reset_new_rows()
    state = transport.receive(meta)
    import_qwen4_state(*_locations(runner, batch), state)
    req = batch.reqs[0]
    req.kv.mamba_needs_clear = False
    req.kv.mamba_cow_src_index = None
    # PREBUILT seeds token history through the pending, uncommitted token.
    req.output_ids.append(token)
    batch.forward_mode = ForwardMode.PREBUILT
    runner.ngram_embedding_manager.prepare_for_forward(batch, chunked_req=None)
    torch.npu.synchronize()
    return token, meta


@torch.inference_mode(False)
def _agree(parallel, outcome):
    """Never let one rank enter a forward if a peer failed to stage its rows."""
    import torch.distributed as dist

    votes = [None] * parallel.tp_size
    dist.all_gather_object(votes, outcome, group=parallel.tp_group.cpu_group)
    # A failing rank retains its original exception and traceback.
    if outcome is not None and any(v != outcome for v in votes):
        raise RuntimeError("Qwen4 PD ranks failed staging or disagree on the request")


@torch.inference_mode()
def run_pd(
    runner,
    ids: list[int],
    transport,
    *,
    root: Path,
    sequence: int,
    rank: int,
    tp: int,
    prefill: bool,
    version: str,
    budget: int = 4,
) -> dict:
    """Run one extend or budget - 1 decodes, using only the active layout's weights."""
    from sglang.srt.runtime_context import get_parallel

    _check_root(root, rank)
    parallel = get_parallel()
    # The endpoint is keyed by physical rank. Only the model subgroup
    # changes when using strided TP2 replicas.
    expected = (
        tuple(range(4))
        if tp == 4
        else next(ranks for ranks in _partitions() if rank in ranks)
    )
    if (
        tp not in (2, 4)
        or parallel.tp_size != tp
        or tuple(parallel.tp_group.ranks) != expected
        or parallel.tp_rank != expected.index(rank)
        or transport.rank != rank % 2
        or type(sequence) is not int
        or sequence < 0
        or type(prefill) is not bool
        or not isinstance(version, str)
        or not version.strip()
        or not ids
        or type(budget) is not int
        or not 2 <= budget <= 16
        or len(ids) + budget
        > min(runner.model_config.context_len, runner.max_total_num_tokens)
    ):
        raise ValueError("Invalid Qwen4 PD placement, transaction or request")
    path = root / f"pd-{sequence}-{rank}.json"
    failed = root / f"pd-{sequence}.failed"
    digest = _digest(ids)
    header = dict(
        sequence=sequence,
        rank=rank,
        tp=tp,
        version=version,
        prompt=digest,
        budget=budget,
    )
    with runner.model_context():
        try:
            vote = None
            try:
                batch = _prompt_batch(runner, ids, budget)
                first = None
                if prefill:
                    if path.exists() or failed.exists():
                        raise ValueError("PD sequence already used")
                else:
                    first, meta = _restore(
                        runner, batch, transport, path, failed, header
                    )
                vote = (sequence, version, digest, budget, prefill, first)
            finally:
                _agree(parallel, vote)

            decode_replays = []
            if prefill:
                first = _forward(runner, batch).item()
                state = export_qwen4_state(*_locations(runner, batch))
                meta = transport.send(state)
                _publish(path, dict(header=header, first=first, transport=meta))
                tokens = [first]
            else:
                # The sampled token has no cache row yet. Allocate exactly one
                # row before each forward and never re-execute the prompt.
                tokens = [first]
                next_ids = torch.tensor([first], dtype=torch.int64, device=batch.device)
                for _ in range(1, budget):
                    batch.input_ids = next_ids.to(torch.int64)
                    batch.prepare_for_decode()
                    next_ids = _forward(runner, batch, decode_replays=decode_replays)
                    tokens.append(next_ids.item())
            return dict(
                role="prefill" if prefill else "decode",
                tokens=tokens,
                nbytes=meta["nbytes"],
                transfer_ms=meta["transfer_ms"],
                prefill_steps=int(prefill),
                decode_steps=0 if prefill else budget - 1,
                graph_steps=_graph_hits(decode_replays, 0 if prefill else budget - 1),
                checksum_verified=not prefill and bool(meta.get("sha256")),
            )
        except Exception:
            failed.touch(mode=0o600, exist_ok=True)
            raise
        finally:
            torch.npu.synchronize()
            runner.req_to_token_pool.clear()
            runner.token_to_kv_pool_allocator.clear()
