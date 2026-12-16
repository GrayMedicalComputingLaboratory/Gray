"""Device selection and explicit cleanup between workloads."""

from __future__ import annotations

import gc

import torch


def _device_count(kind: str) -> int:
    if kind == "mps":
        return int(torch.backends.mps.is_available())
    backend = getattr(torch, kind, None)
    if backend is None or not backend.is_available():
        return 0
    return backend.device_count()


def resolve_device(device: str | int | torch.device = "auto") -> torch.device:
    """Resolve a device without switching the process to another accelerator."""
    if isinstance(device, bool) or not isinstance(device, (str, int, torch.device)):
        raise TypeError("expected a device name, CUDA index or torch.device")
    if device == "auto":
        for kind in ("cuda", "xpu", "mps"):
            if _device_count(kind):
                return torch.device(kind)
        return torch.device("cpu")
    if isinstance(device, int):
        device = f"cuda:{device}"
    if isinstance(device, str):
        try:
            resolved = torch.device(device)
        except (RuntimeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid device: {device}") from exc
        # Some PyTorch builds silently truncate large indices to signed bytes.
        if ":" in device and resolved.index != int(device.rsplit(":", 1)[1]):
            raise ValueError(f"device index out of range: {device}")
    else:
        resolved = device
    if resolved.type in {"cuda", "xpu", "mps"}:
        index = resolved.index if resolved.index is not None else 0
        if not 0 <= index < _device_count(resolved.type):
            raise ValueError(f"device unavailable: {resolved}")
    return resolved


def release_memory(*objects: object, device: str | int | torch.device = "auto") -> list[None]:
    """Collect garbage and clear unused caches for the selected backend.

    Reassign the placeholders to drop caller references, for example
    model, optimizer = release_memory(model, optimizer). For cleanup after
    dropping references, delete variables first and then call release_memory().
    """
    backend = resolve_device(device).type
    cleared = [None] * len(objects)
    del objects
    gc.collect()
    if backend in {"cuda", "xpu", "mps"}:
        getattr(torch, backend).empty_cache()
    return cleared
