"""Opt-in, host-side timing of a single scheduler thread's PD role switch."""

import json
import logging
import os
import threading
import time
import weakref
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

_active = ContextVar("pd_switch_profile", default=None)
logger = logging.getLogger(__name__)


class _Profile:
    def __init__(self):
        self.owner = threading.get_ident()
        self.functions = {}
        self.counters = {
            f"{operation}_{unit}": 0
            for operation in ("register", "deregister", "reregister")
            for unit in ("regions", "bytes")
        }
        self.released = set()
        self.engine = None
        self.children_ns = 0

    def record(self, name, elapsed):
        stats = self.functions.setdefault(
            name, {"self_ns": 0, "total_ns": 0, "calls": 0}
        )
        stats["calls"] += 1
        stats["total_ns"] += elapsed
        stats["self_ns"] += elapsed - self.children_ns

    def publish(self, directory, **fields):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        # Only aggregate counts leave the process. Never serialize region addresses.
        payload = dict(**fields, functions=self.functions, counters=self.counters)
        with NamedTemporaryFile(dir=path, mode="w", delete=False) as out:
            json.dump(payload, out)
        os.replace(out.name, path / f"{fields['pid']}-{fields['start_ns']}.json")


def _current():
    profile = _active.get()
    if profile is not None and profile.owner == threading.get_ident():
        return profile


def count(name, value=1):
    profile = _current()
    if profile is not None:
        profile.counters[name] = profile.counters.get(name, 0) + value


def observe_engine(engine, *, teardown=False):
    profile = _current()
    if profile is not None:
        with suppress(Exception):
            if teardown:
                profile.engine = weakref.ref(engine)
            elif profile.engine is not None:
                count("engine_reused", int(profile.engine() is engine))


def record_regions(operation, regions, rc=0):
    """Count deduplicated engine batches. Failed deregistration frees no known region."""
    profile = _current()
    if profile is None:
        return
    with suppress(Exception):
        count(f"{operation}_regions", len(regions))
        count(f"{operation}_bytes", sum(int(length) for _, length in regions))
        if rc != 0:
            count(f"{operation}_failures")
        elif operation == "deregister":
            profile.released.update(regions)
        else:
            reused = profile.released.intersection(regions)
            count("reregister_regions", len(reused))
            count("reregister_bytes", sum(int(length) for _, length in reused))
            profile.released.difference_update(reused)


@contextmanager
def timed(name):
    """Charge only direct child intervals to their parent. No device fences."""
    profile = _current()
    if profile is None:
        yield
        return
    try:
        start = time.perf_counter_ns()
    except Exception:
        yield
        return
    previous = profile.children_ns
    profile.children_ns = 0
    try:
        yield
    finally:
        elapsed = profile.children_ns
        with suppress(Exception):
            elapsed = time.perf_counter_ns() - start
            profile.record(name, elapsed)
        profile.children_ns = previous + elapsed


def profile_switch(rank):
    def decorate(handle):
        @wraps(handle)
        def wrapped(scheduler, recv_req):
            directory = os.getenv("SGLANG_PD_SWITCH_PROFILE_DIR")
            if not directory:
                return handle(scheduler, recv_req)
            try:
                old = scheduler.disaggregation_mode.value
                new = recv_req.new_role.lower()
                roles = ("prefill", "decode")
                if old not in roles or new not in roles:
                    raise ValueError("Unsupported role")
                tp_rank = int(rank())
                profile = _Profile()
                start = time.perf_counter_ns()
                token = _active.set(profile)
            except Exception:
                return handle(scheduler, recv_req)
            result = None
            try:
                result = handle(scheduler, recv_req)
                return result
            finally:
                _active.reset(token)
                try:
                    end = time.perf_counter_ns()
                    profile.record("handle_pd_role_switch", end - start)
                    profile.publish(
                        directory,
                        rank=tp_rank,
                        pid=os.getpid(),
                        old_role=old,
                        new_role=new,
                        prepare=bool(recv_req.prepare_only),
                        success=bool(result and result.success),
                        start_ns=start,
                        end_ns=end,
                    )
                except Exception:
                    logger.warning("Could not save PD switch profile")

        return wrapped

    return decorate
