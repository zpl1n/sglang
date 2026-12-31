"""Runtime prefill<->decode role switching for PD disaggregation.

The token KV pool is role-independent and never reallocated; only the
role-specific disaggregation structures are torn down and rebuilt on a flip.
Kept out of scheduler.py to avoid growing it further.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, Optional, Tuple

from sglang.srt.disaggregation import switch_profile as pd_profile
from sglang.srt.disaggregation.common.conn import CommonKVReceiver
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake import registration_reuse
from sglang.srt.managers.io_struct import PdRoleSwitchReqInput, PdRoleSwitchReqOutput
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_parallel,
)
from sglang.srt.utils import get_available_gpu_memory

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


class PdRoleSwitchRestart(Exception):
    """Break out of the current role's event loop after a successful switch."""


def run_event_loop_supervisor(
    scheduler: Scheduler, dispatch_once: Callable[[Scheduler], None]
) -> None:
    """Re-dispatch the scheduler event loop after each runtime role switch."""
    while True:
        try:
            return dispatch_once(scheduler)
        except PdRoleSwitchRestart:
            logger.info(
                "Re-dispatching event loop after PD role switch -> %s",
                scheduler.disaggregation_mode.value,
            )


@pd_profile.profile_switch(lambda: get_parallel().tp_rank)
def handle_pd_role_switch(
    scheduler: Scheduler, recv_req: PdRoleSwitchReqInput
) -> PdRoleSwitchReqOutput:
    """Flip the scheduler's disaggregation role at runtime. The instance must be
    idle; rebuild failure is fatal to the instance (no in-place rollback)."""
    old_role = scheduler.disaggregation_mode.value
    new_role = (recv_req.new_role or "").lower()

    def _fail(msg: str, safe_to_restore: bool = False) -> PdRoleSwitchReqOutput:
        logger.warning(
            "PD role switch rejected (%s -> %s): %s", old_role, new_role, msg
        )
        return PdRoleSwitchReqOutput(
            success=False,
            message=msg,
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=safe_to_restore,
        )

    # Eager NPU serving must remain eager across flips. Do not force graph
    # capture or demand a graph budget when decode graphs are disabled.
    enable_graphs = new_role == "decode" and not (
        get_device().device == "npu"
        and get_exec().graph.cuda_graph_config.decode.backend == Backend.DISABLED
    )
    reuse = getattr(scheduler, "_pd_reuse_enabled", False) is True

    def _preflight():
        if reuse:
            updater = getattr(scheduler, "weight_updater", None)
            if (
                getattr(updater, "offload_tags", None)
                or getattr(updater, "_session", None) is not None
                or getattr(scheduler, "_pd_registration_handoff", None) is not None
            ):
                return _fail(
                    "registration unavailable during a memory or weight update"
                )
        rejection = _reject_reason(scheduler, new_role)
        if rejection is not None:
            return _fail(*rejection)
        if new_role == old_role:
            return PdRoleSwitchReqOutput(
                success=True,
                message="already in target role",
                old_role=old_role,
                new_role=new_role,
            )
        if not scheduler.is_fully_idle():
            return _fail(
                "instance is not idle; drain all requests before switching",
                safe_to_restore=True,
            )
        # is_fully_idle skips them so a weight update can flush during a retract
        # pause, but the teardown would drop them unanswered.
        if scheduler.request_lists().get(ListKind.PD_HELD):
            return _fail(
                "a retract pause holds requests; resume generation and drain them before switching",
                safe_to_restore=True,
            )

        required_graph_gb = recv_req.decode_cuda_graph_memory_gb
        will_capture_graphs = (
            enable_graphs and not scheduler.tp_worker.get_decode_cuda_graph_bs()
        )
        if will_capture_graphs and required_graph_gb is None:
            return _fail(
                "decode_cuda_graph_memory_gb is required before capturing decode graphs",
                safe_to_restore=True,
            )
        if will_capture_graphs and required_graph_gb is not None:
            if required_graph_gb < 0:
                return _fail(
                    "decode_cuda_graph_memory_gb must be non-negative",
                    safe_to_restore=True,
                )
            try:
                available_graph_gb = get_available_gpu_memory(
                    scheduler.device, get_device().gpu_id
                )
            except Exception as e:
                return _fail(
                    f"failed to check decode CUDA graph headroom: {e}",
                    safe_to_restore=True,
                )
            if available_graph_gb < required_graph_gb:
                return _fail(
                    "insufficient decode CUDA graph headroom: "
                    f"required={required_graph_gb:.3f} GB, "
                    f"available={available_graph_gb:.3f} GB",
                    safe_to_restore=True,
                )
        return None

    if reuse:
        try:
            result = _preflight()
        except Exception as error:
            result = _fail(f"preflight failed: {error}")
        rejected = registration_reuse.preflight_vote(result)
        if rejected:
            return _fail(rejected)
    else:
        result = _preflight()
    if result is not None:
        return result

    if recv_req.prepare_only:
        # The tokenizer checks every DP worker before allowing any teardown.
        return PdRoleSwitchReqOutput(
            success=True,
            message="ready",
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=True,
        )

    scheduler._pd_role_switch_in_progress = True
    try:
        # Teardown + role flip + rebuild are one logical atomic step. If any of
        # them raises, the instance is left half-torn-down (old role released,
        # new role not up) and isn't safe to serve, so mark it unhealthy. There
        # is no in-place rollback.
        try:
            handoff = (
                registration_reuse.registration_handoff(scheduler)
                if reuse
                else nullcontext()
            )
            with handoff as pending:
                with pending.drain() if pending is not None else nullcontext():
                    with pd_profile.timed("teardown_disaggregation"):
                        teardown_disaggregation(scheduler)
                with pd_profile.timed("gc_controller.on_cache_reset"):
                    scheduler.gc_controller.on_cache_reset()
                with pd_profile.timed("context.override"):
                    get_context().override(
                        "role_switch.flip", disaggregation_mode=new_role
                    )
                with pd_profile.timed("Scheduler.init_disaggregation"):
                    scheduler.init_disaggregation()
        except Exception as e:
            scheduler._pd_role_switch_unhealthy = True
            logger.critical(
                "PD role switch (%s -> %s) failed during teardown/rebuild; instance unhealthy: %s",
                old_role,
                new_role,
                e,
            )
            return _fail(
                f"role switch failed; instance unhealthy, restart required: {e}"
            )

        if enable_graphs:
            # Best-effort deferred capture; a failure only degrades to eager.
            try:
                scheduler.tp_worker.ensure_decode_cuda_graphs(
                    recv_req.decode_cuda_graph_bs
                )
            except Exception:
                logger.exception("Decode CUDA graph capture on role switch failed")

        # Break out of the old-role event loop so the supervisor re-dispatches.
        scheduler._event_loop_should_restart = True
        logger.info("PD role switch succeeded: %s -> %s", old_role, new_role)
        return PdRoleSwitchReqOutput(
            success=True, message="ok", old_role=old_role, new_role=new_role
        )
    except Exception as e:
        logger.exception("PD role switch failed")
        return _fail(f"role switch raised: {e}")
    finally:
        scheduler._pd_role_switch_in_progress = False


def _reject_reason(scheduler: Scheduler, new_role: str) -> Optional[Tuple[str, bool]]:
    """Why the switch must be rejected before draining, or None to proceed.

    Table-driven: the first failing precondition's message is returned.
    """
    sa = scheduler.server_args
    km = _current_kv_manager(scheduler)
    # (failed?, safe to restore routing?, lazy message)
    checks = (
        (
            not sa.enable_pd_role_switch,
            True,
            lambda: "--enable-pd-role-switch is not set on this instance",
        ),
        (
            scheduler._pd_role_switch_unhealthy,
            False,
            lambda: (
                "instance is unhealthy after a failed role switch; restart required"
            ),
        ),
        (
            scheduler._pd_role_switch_in_progress,
            False,
            lambda: "another role switch is already in progress",
        ),
        (
            new_role not in ("prefill", "decode"),
            True,
            lambda: f"invalid new_role={new_role!r}",
        ),
        (
            scheduler.disaggregation_mode == DisaggregationMode.NULL,
            True,
            lambda: "instance is not running in PD disaggregation mode",
        ),
        (
            km is not None and not km.supports_role_switch,
            True,
            lambda: (
                f"transfer backend {get_disagg().disaggregation_transfer_backend!r} "
                "does not support runtime role switch"
            ),
        ),
        (
            getattr(km, "enable_staging", False),
            True,
            lambda: (
                "staging buffer (SGLANG_DISAGG_STAGING_BUFFER) is not supported with runtime role switch"
            ),
        ),
    )
    return next(
        ((msg(), safe_to_restore) for failed, safe_to_restore, msg in checks if failed),
        None,
    )


def _current_kv_manager(scheduler: Scheduler):
    """The KV manager of the current role's disaggregation queue, or None."""
    if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
        q = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    elif scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        q = getattr(scheduler, "disagg_decode_prealloc_queue", None)
    else:
        q = None
    return getattr(q, "kv_manager", None) if q is not None else None


def shutdown_mooncake_pd(scheduler: Scheduler) -> None:
    """Retire the final TP2 PD engine on a clean NPU shutdown, never on a flip."""
    if (
        not scheduler.server_args.enable_pd_role_switch
        or scheduler.tp_size != 2
        or get_device().device != "npu"
        or get_disagg().disaggregation_transfer_backend != "mooncake"
        or get_parallel().pp_size != 1
        or get_parallel().dp_size != 1
        or not scheduler.disable_radix_cache
        or scheduler._pd_role_switch_in_progress
        or scheduler._pd_role_switch_unhealthy
        or getattr(scheduler, "_pd_registration_handoff", None) is not None
        or getattr(scheduler, "qwen4_handoff", None) is not None
    ):
        return

    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
        is_pd_only_mooncake_engine,
        release_pd_mooncake_engine,
    )

    km = _current_kv_manager(scheduler)
    updater = getattr(scheduler, "weight_updater", None)
    if (
        km is None
        or km._stopped
        or km.enable_staging
        or not is_pd_only_mooncake_engine(km.engine)
        or getattr(updater, "offload_tags", None)
        or getattr(updater, "_session", None) is not None
        or not scheduler.is_fully_idle()
        or scheduler.request_lists().get(ListKind.PD_HELD)
    ):
        return

    # The ordinary teardown is best-effort. Use the handoff drain barrier to
    # join workers and executors and reject failed or outstanding transfers.
    # A failed drain or deregistration must leave the shared engine alive.
    assert_empty(scheduler.request_lists(), PD_KINDS)
    transport = km.teardown(preserve_registration=True)
    transport.strict_registration = True
    transport.close()
    if transport.registered_regions():
        raise RuntimeError("Mooncake registrations remain after shutdown")
    _clear_disaggregation_queues(scheduler)
    release_pd_mooncake_engine(km.engine)


def teardown_disaggregation(scheduler: Scheduler) -> None:
    """Release the current role's disaggregation structures (queues, metadata
    buffers, KV transfer manager) so the other role can be rebuilt."""
    assert_empty(scheduler.request_lists(), PD_KINDS)
    pending = (
        getattr(scheduler, "_pd_registration_handoff", None)
        if getattr(scheduler, "_pd_reuse_enabled", False) is True
        else None
    )
    km = _current_kv_manager(scheduler)
    if km is not None:
        if pending is not None:
            pending.detach(km)
        else:
            km.teardown()
    _clear_disaggregation_queues(scheduler)


def _clear_disaggregation_queues(scheduler: Scheduler) -> None:
    if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
        scheduler.disagg_prefill_bootstrap_queue = None
    elif scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        scheduler.disagg_decode_prealloc_queue = None
        scheduler.disagg_decode_transfer_queue = None
        # clear socket ctx in CommonKVReceiver
        with pd_profile.timed("CommonKVReceiver.close_all_sockets"):
            CommonKVReceiver.close_all_sockets()
    scheduler.disagg_metadata_buffers = None
    scheduler.req_to_metadata_buffer_idx_allocator = None
    with pd_profile.timed("_release_prefix_cache_for_role_switch"):
        _release_prefix_cache_for_role_switch(scheduler)


def _release_prefix_cache_for_role_switch(scheduler: Scheduler) -> None:
    """Release the prefix (radix/hicache) cache so a flip works with radix ON.

    With radix disabled the flip needs nothing here: the disabled cache
    keeps no persistent prefixes and, since the instance is idle before the
    switch, the allocator is already empty. This is the historical
    ``--disable-radix-cache`` path, left untouched by the guard below.

    With radix (or hicache) enabled, finished prefixes stay in the tree and keep
    their KV-pool slots *locked* even while idle. Carried across a role switch
    that means (a) the new role would match against stale prefixes whose KV no
    longer means what it did (corruption) and (b) those locked slots would leak
    on every flip. Reset mirrors ``Scheduler.flush_cache``'s cache-release block
    (the instance is already fully idle, checked before teardown) and, for
    hicache, best-effort clears the storage backend so it is released completely.
    """
    if scheduler.disable_radix_cache:
        return
    tree_cache = scheduler.tree_cache
    if tree_cache is not None:
        clear_storage = getattr(tree_cache, "clear_storage_backend", None)
        if callable(clear_storage):
            try:
                clear_storage()
            except Exception:
                logger.exception("hicache storage release on role switch failed")
        tree_cache.reset()
    scheduler.req_to_token_pool.clear()
    scheduler.token_to_kv_pool_allocator.clear()
