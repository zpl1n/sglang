"""Whole-batch Mooncake registration ownership for drained TP2 PD switches.

Only a live registration may cross a role boundary. A KV offload invalidates
the lease even when a later resume maps different pages at identical addresses.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from sglang.srt.disaggregation import switch_profile as profile


def _freeze(value):
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    return value


@dataclass(eq=False)
class _Lease:
    owners: tuple
    layout: tuple
    session: str
    device: int
    regions: dict

    @classmethod
    def capture(cls, manager):
        args = manager.kv_args
        storage, pool, metadata = args._pd_reuse_buffers

        # Validate against the live pools, not just the cached pointer lists.
        # In particular, BufferKeys.pair uses zip, which can hide a missing tail.
        def check(kind, ptrs, lengths, items, live):
            actual = (tuple(ptrs), tuple(lengths), tuple(items))
            if len({len(values) for values in actual}) != 1 or actual != tuple(
                map(tuple, live)
            ):
                raise RuntimeError(f"Stale or inconsistent {kind} regions")
            if any(n < 0 or (n and not ptr) for ptr, n in zip(ptrs, lengths)):
                raise RuntimeError(f"Invalid {kind} region")

        validate = getattr(storage, "validate_pd_registration", None)
        if validate is not None:
            validate()
        kv = storage.regions(storage.owner)
        check(
            "KV",
            args.kv_data_ptrs,
            args.kv_data_lens,
            args.kv_item_lens,
            (kv.ptrs, kv.lens, kv.item_lens),
        )
        check(
            "AUX",
            args.aux_data_ptrs,
            args.aux_data_lens,
            args.aux_item_lens,
            metadata.get_buf_infos(),
        )
        entries = tuple(storage.wire_entries())
        if not all(
            len(a) == len(entries)
            for a in (
                args.state_types,
                args.state_data_ptrs,
                args.state_data_lens,
                args.state_item_lens,
            )
        ):
            raise RuntimeError("Inconsistent STATE count")
        for i, entry in enumerate(entries):
            live = storage.regions(entry.sub_pool, part=entry.part)
            check(
                "STATE",
                args.state_data_ptrs[i],
                args.state_data_lens[i],
                args.state_item_lens[i],
                (live.ptrs, live.lens, live.item_lens),
            )

        buffers = tuple(metadata.get_buf_tensors())
        owners = (storage, pool, metadata, *buffers)
        layout = tuple(
            _freeze(getattr(args, field, None))
            for field in (
                "kv_item_lens",
                "kv_layer_ids",
                "kv_cache_dtype_str",
                "kv_layout",
                "page_size",
                "aux_item_lens",
                "state_types",
                "state_item_lens",
                "state_sub_pools",
                "state_wire_keys",
                "state_layer_ids",
                "state_dim_per_tensor",
                "state_slice_outer_counts",
                "state_conv_shard_groups",
                "state_window_tails",
                "swa_kv_cache_layout",
            )
        ) + (tuple((str(t.device), tuple(t.stride()), str(t.dtype)) for t in buffers),)
        registrations = manager._kv_args_registrations()
        if len(registrations) != len(args.kv_data_ptrs) + len(args.aux_data_ptrs) + sum(
            map(len, args.state_data_ptrs)
        ):
            raise RuntimeError("Truncated Mooncake buffer keys")
        regions = {r.key: (r.ptr, r.length) for r in registrations if r.length}
        if not regions:
            raise RuntimeError("Empty Mooncake registration")
        return cls(
            owners, layout, manager.engine.get_session_id(), args.gpu_id, regions
        )

    def difference(self, other):
        if self.device != other.device or self.session != other.session:
            return "session"
        if len(self.owners) != len(other.owners) or not all(
            a is b for a, b in zip(self.owners, other.owners)
        ):
            return "owners"
        if self.layout != other.layout or self.regions != other.regions:
            return "layout"
        return None


def defer_registration(manager):
    """Intercept only the opted-in manager. Cold starts and resumes register immediately."""
    args = manager.kv_args
    if not hasattr(args, "_pd_reuse_buffers"):
        return False
    manager.transport.strict_registration = True
    handoff = vars(args).pop("_pd_registration_handoff", None)
    if handoff is not None:
        if handoff.target is not None:
            raise RuntimeError("Duplicate registration target")
        handoff.target = manager
        return True
    lease = _Lease.capture(manager)
    manager.transport.register_all(manager._kv_args_registrations())
    manager.transport.registration_lease = lease
    return True


def _vote(reason, *, require_same=False):
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if group.world_size != 2 or group.cpu_group is None:
        raise RuntimeError("Registration handoff requires a TP2 CPU group")
    reasons = [None] * group.world_size
    dist.all_gather_object(reasons, reason, group=group.cpu_group)
    if require_same:
        if len(set(reasons)) > 1 or "rejected" in reasons:
            return "TP ranks did not unanimously accept the registration handoff"
        return None
    return next((r for r in reasons if r), None)


def preflight_vote(result):
    reason = None
    if result is not None:
        reason = "noop" if result.success else "rejected"
    return _vote(reason, require_same=True)


@contextmanager
def _stage(name):
    # A rank that fails a local step must still join the status vote.
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if _vote("failed" if error else None):
        raise RuntimeError(
            f"Mooncake {name} failed on at least one TP rank: {error or 'peer failure'}"
        ) from error


class RegistrationHandoff:
    """Retain the old transport until both TP ranks can adopt or replace it."""

    def __init__(self):
        self.transport = None
        self.target = None

    def drain(self):
        # Do not let a peer start bootstrap while another is still joining
        # threads or has failed to fence pending writes.
        return _stage("drain")

    def detach(self, manager):
        self.transport = manager.transport
        self.lease = self.transport.registration_lease
        if not self.lease or self.lease.difference(_Lease.capture(manager)):
            raise RuntimeError("Source registration no longer describes live buffers")
        if self.lease.regions != self.transport.registered_regions():
            raise RuntimeError("Unexpected temporary or missing Mooncake registrations")
        if manager.teardown(preserve_registration=True) is not self.transport:
            raise RuntimeError("Lost transport during teardown")

    def commit(self):
        with _stage("target validation"):
            new = self.target
            old = self.transport
            if new is None or old is None or old.registration_lease is not self.lease:
                raise RuntimeError("Expired Mooncake registration")
            if new.transport.registered_regions() or old.transfer_failed:
                raise RuntimeError("Cannot transfer a busy or failed transport")
            candidate = _Lease.capture(new)
            reason = self.lease.difference(candidate)
            if old._engine is not new.engine:
                reason = "engine"
        reason = _vote(reason)
        with _stage("registration"):
            if reason:
                # Never merge overlapping MemFabric ranges across two batches.
                old.close()
                defer_registration(new)
                profile.count("registration_reused", 0)
                profile.count("reuse_fallback_" + reason)
            else:
                new.transport = old
                regions = set(self.lease.regions.values())
                profile.count("registration_reused")
                profile.count("reuse_regions", len(regions))
                profile.count("reuse_bytes", sum(size for _, size in regions))


@contextmanager
def registration_handoff(scheduler):
    pending = RegistrationHandoff()
    # On failure retain the source and target allocations until process exit.
    scheduler._pd_registration_handoff = pending
    with _stage("rebuild"):
        yield pending
    pending.commit()
    scheduler._pd_registration_handoff = None
