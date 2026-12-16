"""GrayAI utils tensor utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .environment import optional


def resolve_device(device: str | int | torch.device = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    if d.type == "cuda" and (d.index or 0) >= torch.cuda.device_count():
        raise ValueError("CUDA device unavailable")
    return d


def map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        items = [map_tensors(v, fn) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value


def tensor_to_numpy(x: torch.Tensor) -> Any:
    optional("numpy", "numpy")
    return x.detach().cpu().numpy().copy()


def require_tensor(value: Any, *, ndim: int | None = None) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError("expected tensor")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions")
    return value
