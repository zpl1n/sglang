"""One synchronous Mooncake write per TP rank for same-layout Qwen4 handoffs.

Use a fresh private directory per pair of engines. The scheduler serializes
handoffs and acknowledges only after both ranks have restored their views.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import stat
import time
from contextlib import suppress
from pathlib import Path

import torch

_CAPACITY = 128 << 20
_DTYPES = {
    str(dtype): dtype
    for dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
        torch.bool,
    )
}
# The shared engine owns these registrations for the process lifetime.
# Even after a timeout the device may still be accessing both regions.
_REGISTERED_BUFFERS = []


def _allocate(gpu_id):
    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
        init_mooncake_transfer_engine,
    )
    from sglang.srt.utils.network import get_local_ip_auto

    if torch.npu.current_device() != gpu_id:
        raise RuntimeError("Qwen4 transfer must run on the scheduler's local NPU")
    engine = init_mooncake_transfer_engine(hostname=get_local_ip_auto(), gpu_id=gpu_id)
    buffers = [
        torch.empty(_CAPACITY, dtype=torch.uint8, device=f"npu:{gpu_id}")
        for _ in range(2)
    ]
    return engine, *buffers, torch.npu.synchronize


def _regions(layout):
    """Infer byte offsets locally. Descending element widths avoid padding."""
    if not isinstance(layout, list) or not layout:
        raise ValueError("Empty Qwen4 state layout")
    offset = 0
    regions = {}
    for name, dtype_name, shape in layout:
        dtype = _DTYPES.get(dtype_name)
        if (
            not isinstance(name, str)
            or not name
            or name in regions
            or dtype is None
            or not isinstance(shape, list)
            or any(type(d) is not int or d <= 0 for d in shape)
            or offset % dtype.itemsize
        ):
            raise ValueError("Invalid Qwen4 state layout")
        end = offset + math.prod(shape) * dtype.itemsize
        if end > _CAPACITY:
            raise ValueError("Qwen4 state exceeds the transfer buffer capacity")
        regions[name] = (offset, end, dtype, shape)
        offset = end
    return regions, offset


def _digest(raw):
    # Optional diagnostic. Only the digest path copies data to host memory.
    return hashlib.sha256(raw.cpu().numpy()).hexdigest()


class Qwen4Transfer:
    """Two fixed staging buffers per rank. Only private peer files carry pointers."""

    def __init__(self, root: Path, slot: str, rank: int, gpu_id: int):
        if slot not in ("regular", "fast") or rank not in (0, 1):
            raise ValueError("Expected regular/fast TP2")
        root = Path(root)
        root.mkdir(mode=0o700, exist_ok=True)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or (
            os.name == "posix"
            and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700)
        ):
            raise ValueError("Qwen4 transfer needs an owner-only directory (0700)")
        self.slot = slot
        self.rank = rank
        self.peer = "fast" if slot == "regular" else "regular"
        self.instance = secrets.token_hex(16)
        self._peer_file = root / f"transfer-{self.peer}-{rank}.json"
        self._failure = root / f"transfer-{rank}.failed"
        self._failed = False
        self._checksum = os.getenv("SGLANG_QWEN4_TRANSFER_CHECKSUM") == "1"
        self._engine, self._tx, self._rx, self._sync = _allocate(gpu_id)
        _REGISTERED_BUFFERS.append((self._tx, self._rx))
        self._engine.batch_register_strict(
            [self._tx.data_ptr(), self._rx.data_ptr()], [_CAPACITY, _CAPACITY]
        )
        endpoint = dict(
            slot=slot,
            rank=rank,
            instance=self.instance,
            capacity=_CAPACITY,
            session=self._engine.get_session_id(),
            ptr=self._rx.data_ptr(),
        )
        # Publish exactly once. Reject a stale directory or duplicate rank.
        tmp = root / f".{self.instance}.tmp"
        tmp.write_text(json.dumps(endpoint), encoding="utf-8")
        try:
            os.link(tmp, root / f"transfer-{slot}-{rank}.json")
        finally:
            tmp.unlink()

    def _endpoint(self):
        if self._failed or self._failure.exists():
            raise RuntimeError("Qwen4 transfer buffers quarantined after failure")
        peer = json.loads(self._peer_file.read_text(encoding="utf-8"))
        if (
            peer["slot"] != self.peer
            or peer["rank"] != self.rank
            or peer["capacity"] != _CAPACITY
            or peer["instance"] == self.instance
            or not peer["session"]
            or type(peer["ptr"]) is not int
            or peer["ptr"] <= 0
        ):
            raise ValueError("Invalid Qwen4 transfer endpoint")
        return peer

    def _quarantine(self):
        self._failed = True
        with suppress(OSError):
            self._failure.touch(mode=0o600)

    def send(self, state: dict[str, torch.Tensor]) -> dict:
        """Pack device tensors and push to the opposite engine's matching TP rank."""
        try:
            peer = self._endpoint()
            start = time.perf_counter()
            names = sorted(state, key=lambda k: -state[k].element_size())
            layout = [[k, str(state[k].dtype), list(state[k].shape)] for k in names]
            regions, nbytes = _regions(layout)
            for name, (begin, end, _, _) in regions.items():
                tensor = state[name]
                if tensor.device != self._tx.device:
                    raise ValueError("Qwen4 state must reside on the local NPU")
                raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                self._tx[begin:end].copy_(raw)
            self._sync()
            packed = time.perf_counter()
            digest = _digest(self._tx[:nbytes]) if self._checksum else None
            before_write = time.perf_counter()
            rc = self._engine.batch_transfer_sync(
                peer["session"], [self._tx.data_ptr()], [peer["ptr"]], [nbytes]
            )
            elapsed_ms = (time.perf_counter() - before_write) * 1000
            if rc != 0:
                raise RuntimeError(f"Qwen4 Mooncake write failed (ret={rc})")
            return dict(
                slot=self.slot,
                rank=self.rank,
                source_instance=self.instance,
                target_instance=peer["instance"],
                layout=layout,
                nbytes=nbytes,
                sha256=digest,
                pack_ms=(packed - start) * 1000,
                transfer_ms=elapsed_ms,
            )
        except Exception:
            self._quarantine()
            raise

    def receive(self, metadata: dict) -> dict[str, torch.Tensor]:
        """Return inbound views. Copy and synchronize them before acknowledging."""
        try:
            peer = self._endpoint()
            if (
                metadata["slot"] != self.peer
                or metadata["rank"] != self.rank
                or metadata["source_instance"] != peer["instance"]
                or metadata["target_instance"] != self.instance
            ):
                raise ValueError("Qwen4 transfer instance or rank mismatch")
            regions, nbytes = _regions(metadata["layout"])
            if type(metadata["nbytes"]) is not int or metadata["nbytes"] != nbytes:
                raise ValueError("Qwen4 transfer byte count mismatch")
            self._sync()
            digest = _digest(self._rx[:nbytes]) if self._checksum else None
            if metadata["sha256"] != digest:
                raise ValueError("Qwen4 transfer checksum mismatch")
            return {
                name: self._rx[begin:end].view(dtype).view(shape)
                for name, (begin, end, dtype, shape) in regions.items()
            }
        except Exception:
            self._quarantine()
            raise
