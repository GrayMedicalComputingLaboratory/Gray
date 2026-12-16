"""Lightweight running averages for scalar training logs."""

from __future__ import annotations

import math

from torch import Tensor, nn


class AverageMeter:
    """Track a scalar and its sample-weighted mean. Empty meters have average zero."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = self.sum = self.avg = 0.0
        self.count = 0

    def update(self, value: float | Tensor, n: int = 1) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        scalar = float(value.detach().item() if isinstance(value, Tensor) else value)
        if not math.isfinite(scalar):
            raise ValueError("expected a finite scalar")
        self.val = scalar
        self.sum += scalar * n
        self.count += n
        self.avg = self.sum / self.count

    def compute(self) -> float:
        return self.avg


def freeze(module: nn.Module) -> nn.Module:
    """Disable parameter gradients and discard stale gradients. Preserve module mode."""
    module.requires_grad_(False)
    for param in module.parameters():
        param.grad = None
    return module


def unfreeze(module: nn.Module) -> nn.Module:
    """Enable gradients on all parameters in the supplied module."""
    return module.requires_grad_(True)
