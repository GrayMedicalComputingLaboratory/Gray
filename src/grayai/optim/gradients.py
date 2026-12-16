"""GrayAI optim gradients utilities."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor


def gradient_norms(named: Iterable[tuple[str, Tensor]]) -> dict[str, float | None]:
    return {n: None if p.grad is None else float(p.grad.detach().norm()) for n, p in named}


def clip_gradients_(params: Iterable[Tensor], max_norm: float) -> float:
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    return float(torch.nn.utils.clip_grad_norm_(list(params), max_norm, error_if_nonfinite=True))


def clip_grad_norm(params: Iterable[Tensor], max_norm: float, *, scale: float = 1.0) -> float:
    """Unscale gradients once before clipping, returning the original unscaled norm."""
    import math

    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("invalid scale or maximum norm")
    tensors = list(params)
    if len(set(map(id, tensors))) != len(tensors):
        raise ValueError("duplicate parameters")
    if scale != 1:
        for t in tensors:
            if t.grad is not None:
                t.grad.div_(scale)
    return clip_gradients_(tensors, max_norm)


def accumulation_step(index: int, total: int, factor: int) -> tuple[float, bool]:
    """Return loss multiplier and end of window for equal-size microbatches."""
    if not 0 <= index < total or factor < 1:
        raise ValueError("invalid window")
    width = min(factor, total - index // factor * factor)
    return 1 / width, (index + 1) % factor == 0 or index == total - 1
