"""Single-request state transfer between matched eager Qwen4 decode ranks.

The caller owns the stream fences, TP-rank/weight-version checks and slot
lifetime. Pass the *physical* slots for the committed prefix in token order.
The sampled token awaiting its first forward has no cache row yet. Import
requires exclusive, already allocated destination slots.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool


class _Rows(NamedTuple):
    tensor: torch.Tensor
    index: torch.Tensor | None

    @property
    def shape(self):
        if self.index is None:
            return self.tensor.shape
        return (self.index.numel(), *self.tensor.shape[1:])

    def read(self, device):
        if self.index is None:
            # Even a same-device snapshot must outlive reuse of the source slot.
            return self.tensor.to(
                device=device, copy=True, memory_format=torch.contiguous_format
            )
        return self.tensor.index_select(0, self.index).to(device=device)

    def write(self, value):
        if self.index is None:
            self.tensor.copy_(value)
        else:
            self.tensor[self.index] = value.to(self.tensor.device).contiguous()


def _indices(value, name):
    ids = torch.as_tensor(value, device="cpu")
    if ids.dtype not in (torch.int32, torch.int64) or not ids.numel():
        raise ValueError(f"{name} must contain integer indices")
    return ids.long()


def _slot(value, name):
    ids = _indices(value, name)
    if ids.numel() != 1 or ids.item() <= 0:
        raise ValueError(f"{name} must be a single non-padding slot")
    return ids.item()


def _plan(pool: QSATokenToKVPool, token_indices, req_pool_idx, mamba_pool_idx):
    # Resolve and check all addresses before any write. Page zero and both
    # request/state slot zeros are reserved padding sinks in the static pools.
    req = _slot(req_pool_idx, "req_pool_idx")
    slot = _slot(mamba_pool_idx, "mamba_pool_idx")
    mamba = pool.mamba_pool
    if (
        not hasattr(mamba, "_iter_transfer_state_entries")
        or mamba.replayssm_write_pos is not None
    ):
        raise ValueError("Qwen4 transfer requires a static MambaPool without ReplaySSM")
    full = pool.full_kv_pool
    if getattr(full, "shard_size", 1) != 1 or getattr(
        full, "is_quantized_kv_cache", False
    ):
        raise ValueError("Qwen4 transfer requires unstriped BF16 KV")
    page, ratio, ring = pool.page_size, pool.qsa_compress_ratio, pool.qsa_ring_size
    if req >= pool.qsa_num_request_slots or slot > mamba.size:
        raise ValueError("Request or recurrent slot out of bounds")
    ids = _indices(token_indices, "token_indices")
    if ids.ndim != 1:
        raise ValueError("token_indices must be a vector")
    length = ids.numel()
    starts = ids[::page]
    expected = (
        starts.repeat_interleave(page)[:length]
        + torch.arange(length, device="cpu") % page
    )
    if (
        starts.min() < page
        or starts.max() >= pool.size + page
        or (starts % page).any()
        or starts.unique().numel() != starts.numel()
        or not ids.equal(expected)
    ):
        raise ValueError("Expected distinct, aligned KV pages in logical token order")

    device = pool.qsa_rope_position_buffer.device
    # The end token of each *finished* block owns its compressed key. A
    # partial block has only live ring entries; unused rows may belong to the
    # previous occupant of the request slot and must not be exported.
    compressed = (ids[ratio - 1 :: ratio] // ratio).to(device)
    tail = torch.arange(length - length % ratio, length, device="cpu")
    pending = (req * ring + tail % ring).to(device)
    tokens = ids.to(device)
    rows = {}
    for layer in pool.full_attention_layer_id_mapping:
        k, v = pool.get_kv_buffer(layer)
        for name, buf in (("k", k), ("v", v)):
            if buf.dtype != torch.bfloat16:
                raise ValueError("Qwen4 transfer requires BF16 KV")
            # NPU paged [pages, page_size, H, D], FIA [tokens, 1, H, D]
            # and flat [tokens, H, D] all share the same physical row order.
            rows[f"kv.{name}.{layer}"] = _Rows(buf.view(-1, *buf.shape[-2:]), tokens)
        if compressed.numel():
            buf = pool.get_qsa_compressed_k_buffer(layer)
            if buf.dtype != torch.bfloat16:
                raise ValueError("Qwen4 transfer requires a BF16 QSA indexer")
            rows[f"qsa.compressed_k.{layer}"] = _Rows(buf, compressed)
        if pending.numel():
            rows[f"qsa.pending_k.{layer}"] = _Rows(
                pool.get_qsa_key_state_buffer(layer), pending
            )
    if pending.numel():
        rows["qsa.pending_rope"] = _Rows(pool.qsa_rope_position_buffer, pending)

    # Reuse PD's transferable list. GDN conv and temporal, and any enabled
    # PLE short-conv and n-gram buffers are all keyed by the working slot.
    counts = Counter()
    for field, buf, _, layer in mamba._iter_transfer_state_entries():
        name = f"mamba.{field}.{layer}"
        rows[f"{name}.{counts[name]}"] = _Rows(buf.narrow(0, slot, 1), None)
        counts[name] += 1
    layout = torch.tensor(
        [1, page, ratio, ring, length], dtype=torch.int64, device="cpu"
    )
    return layout, rows


@torch.no_grad()
def export_qwen4_state(
    kv_pool: QSATokenToKVPool,
    token_indices,
    req_pool_idx,
    mamba_pool_idx,
    *,
    device=None,
) -> dict[str, torch.Tensor]:
    """Snapshot one rank into independent dense tensors, optionally on CPU."""
    layout, rows = _plan(kv_pool, token_indices, req_pool_idx, mamba_pool_idx)
    if device is None:
        device = kv_pool.qsa_rope_position_buffer.device
    state = {"_layout": layout.to(device)}
    state.update((name, entry.read(device)) for name, entry in rows.items())
    return state


@torch.no_grad()
def import_qwen4_state(
    kv_pool: QSATokenToKVPool,
    token_indices,
    req_pool_idx,
    mamba_pool_idx,
    state: dict[str, torch.Tensor],
) -> None:
    """Validate the whole payload, then scatter to the destination's own slots."""
    layout, rows = _plan(kv_pool, token_indices, req_pool_idx, mamba_pool_idx)
    if state.keys() != {"_layout", *rows}:
        raise ValueError("Qwen4 state keys do not match the destination")
    header = state["_layout"]
    if (
        not isinstance(header, torch.Tensor)
        or header.dtype != layout.dtype
        or not header.cpu().equal(layout)
    ):
        raise ValueError("Qwen4 state layout or committed length mismatch")
    for name, entry in rows.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.shape != entry.shape
            or value.dtype != entry.tensor.dtype
        ):
            raise ValueError(f"Qwen4 state shape or dtype mismatch for {name}")
    for name, entry in rows.items():
        entry.write(state[name])
