"""Restore a Qwen4 continuation into an idle, ordinary TP2 decode batch.

The client's input is the original prompt followed by all tokens sampled at
the source. Its last token has no KV yet. Keep that token in the *input* so
the normal decode path returns only the new suffix, including logprobs and
expert rows. Never synthesize a prefill result or append a handoff token.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.distributed as dist

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.allocation import alloc_for_extend
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_schedule
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

Restore = Callable[["QSATokenToKVPool", torch.Tensor, int, torch.Tensor], None]


def _validate(scheduler: Scheduler, running_batch: ScheduleBatch, req: Req) -> None:
    if (
        not running_batch.is_empty()
        or scheduler.chunked_req is not None
        or len(scheduler.waiting_queue) != 1
        or scheduler.waiting_queue[0] is not req
    ):
        raise ValueError("Qwen4 resume requires an idle engine and one waiting request")
    if (
        scheduler.tp_size != 2
        or get_parallel().pp_size != 1
        or get_parallel().dp_size != 1
        or not get_schedule().disable_overlap_schedule
        or not scheduler.disable_radix_cache
        or scheduler.enable_priority_preemption
        or scheduler.enable_hisparse
        or scheduler.dllm_config is not None
        or not scheduler.spec_algorithm.is_none()
    ):
        raise ValueError(
            "Qwen4 resume requires plain TP2 without overlap, radix or preemption"
        )
    if (
        req.finished()
        or req.to_finish is not None
        or req.output_ids
        or req.is_retracted
        or req.kv.holds_kv
        or req.kv.holds_mamba
        or req.prefix_len
        or len(req.origin_input_ids) < 2
        or req.sampling_params.max_new_tokens < 1
    ):
        raise ValueError(
            "Expected a fresh continuation with a prefix and a pending token"
        )
    if (
        req.session is not None
        or req.multimodal_inputs is not None
        or req.input_embeds is not None
        or req.positional_embed_overrides is not None
        or req.grammar is not None
        or req.beam_group is not None
        or req.return_hidden_states
    ):
        raise ValueError("Qwen4 resume only supports plain token IDs")
    params = req.sampling_params
    if (
        params.top_k != 1
        or params.presence_penalty
        or params.frequency_penalty
        or params.repetition_penalty != 1
    ):
        raise ValueError(
            "Qwen4 resume requires greedy sampling without history penalties"
        )
    prompt_len = len(req.origin_input_ids)
    if req.return_logprob and req.logprob_start_len not in (-1, prompt_len):
        raise ValueError("Qwen4 resume can only return suffix logprobs")
    if req.return_routed_experts and req.routed_experts_start_len != prompt_len - 1:
        raise ValueError("Routed expert rows must start at the pending token")
    allocator = scheduler.token_to_kv_pool_allocator
    # Avoid a retraction into the regular prefill queue mid-continuation.
    required = prompt_len - 1 + params.max_new_tokens
    if (
        required > allocator.available_size()
        or required > scheduler.req_to_token_pool.req_to_token.shape[1]
    ):
        raise ValueError("Insufficient KV capacity for the entire continuation")


def _prepare(scheduler: Scheduler, req: Req, restore: Restore) -> ScheduleBatch:
    pool = scheduler.req_to_token_pool
    allocator = scheduler.token_to_kv_pool_allocator
    committed = len(req.origin_input_ids) - 1
    req.init_next_round_input()
    req.extend_end = committed
    batch = ScheduleBatch.init_new(
        [req],
        pool,
        allocator,
        scheduler.tree_cache,
        scheduler.model_config,
        scheduler.spec_algorithm,
    )
    # PD prepare_for_prebuilt assumes a pending *output* token and would
    # advance seq_lens one too far here. Supply the committed lengths directly
    # as in the HiSparse staging-to-decode transition. Only the allocator runs.
    batch.forward_mode = ForwardMode.PREBUILT
    batch.prefix_lens = [0]
    batch.extend_lens = [committed]
    batch.extend_num_tokens = committed
    batch.seq_lens_cpu = torch.tensor([committed], dtype=torch.int64)
    batch.seq_lens = batch.seq_lens_cpu.to(batch.device)
    batch.orig_seq_lens = batch.seq_lens.to(torch.int32)
    batch.seq_lens_sum = committed
    batch.multimodal_inputs = [req.multimodal_inputs]
    batch.out_cache_loc, batch.req_pool_indices, batch.req_pool_indices_cpu = (
        alloc_for_extend(batch)
    )
    # Drain deferred row initialization *before* restoring the live GDN and
    # PLE state. Otherwise forward entry may reset the newly imported row.
    kv_storage_of(pool, allocator).reset_new_rows()
    row = req.kv.req_pool_idx
    state_slot = allocator.state_ids(pool.state_sub_pool).ids(
        pool.req_index_to_mamba_index_mapping[row]
    )
    restore(allocator.get_kvcache(), batch.out_cache_loc, row, state_slot)
    req.kv.mamba_needs_clear = False
    req.kv.mamba_cow_src_index = None
    req.prefix_len = req.already_computed = committed
    req.cached_tokens = req.cached_tokens_device = committed

    if batch.return_logprob:
        batch.top_logprobs_nums = [req.logprob.top_logprobs_num]
        batch.token_ids_logprobs = [req.logprob.token_ids_logprob]
    batch.sampling_info = SamplingBatchInfo(
        vocab_size=scheduler.model_config.vocab_size, device=batch.device
    )
    scheduler.sampling_params_pool.admit(batch.reqs)
    # Like PD admission, seed any token history needed before switching the
    # batch to DECODE. In DECODE the embedding manager assumes it already exists.
    scheduler.ngram_embedding_manager.prepare_for_forward(batch, chunked_req=None)
    pending = torch.tensor(
        [req.origin_input_ids[-1]], dtype=torch.int64, device=batch.device
    )
    scheduler.future_map.stash_bonus_tokens(batch.req_pool_indices, pending)
    batch.input_ids = None
    return batch


def _rollback(scheduler: Scheduler, req: Req) -> None:
    if req.owner_list is not scheduler.waiting_queue:
        move([req], scheduler.waiting_queue)
    scheduler.sampling_params_pool.release(req)
    if req.kv.holds_kv and not req.kv.is_kv_released:
        release_kv_cache(req, scheduler.tree_cache, checkpoint=False)
    else:
        # Allocation can fail after handing out a request/state slot but
        # before committing any KV. release_kv_cache requires a nonempty row.
        pool = scheduler.req_to_token_pool
        storage = kv_storage_of(pool, scheduler.token_to_kv_pool_allocator)
        if req.kv.holds_mamba:
            storage.release_state(pool.state_sub_pool, req)
        if req.kv.holds_kv:
            storage.release_row(req)
    req.prefix_len = req.already_computed = 0
    req.cached_tokens = req.cached_tokens_device = 0
    req.extend_end = None


def resume_for_decode(
    scheduler: Scheduler,
    running_batch: ScheduleBatch,
    req: Req,
    restore: Restore,
) -> ScheduleBatch:
    """Return a running batch for the normal update_running_batch step.

    All TP ranks must enter together. The restore callback is rank-local and
    must not issue collectives. On failure every rank rolls back, leaving the
    request in the waiting queue for the scheduler to abort, never to prefill.
    """
    started = False
    error = None
    try:
        _validate(scheduler, running_batch, req)
        started = True
        try:
            batch = _prepare(scheduler, req, restore)
        finally:
            # Include asynchronous device failures in the TP vote and finish
            # writes before publishing or reusing a partially restored slot.
            torch.get_device_module(scheduler.req_to_token_pool.device).synchronize()
        req.time_stats.set_forward_entry_time()
        move([req], scheduler.running_reqs)
    except Exception as exc:
        error = exc

    failed = torch.tensor([int(error is not None)], dtype=torch.int32, device="cpu")
    try:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=scheduler.tp_cpu_group)
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError("Qwen4 resume failed on another TP rank")
    except Exception:
        if started:
            _rollback(scheduler, req)
        raise
    return batch
