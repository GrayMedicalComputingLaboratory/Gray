"""GrayAI optim factory utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch


def create_optimizer(
    name: str | Callable, params: Iterable, **kwargs: Any
) -> torch.optim.Optimizer:
    choices = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    ctor = choices[name.lower()] if isinstance(name, str) else name
    return ctor(params, **kwargs)


def create_scheduler(name: str | Callable, optimizer: torch.optim.Optimizer, **kwargs: Any) -> Any:
    lr = torch.optim.lr_scheduler
    choices = {
        "step": lr.StepLR,
        "cosine": lr.CosineAnnealingLR,
        "plateau": lr.ReduceLROnPlateau,
        "linear": lr.LinearLR,
    }
    ctor = choices[name.lower()] if isinstance(name, str) else name
    return ctor(optimizer, **kwargs)


def warmup_factor(step: int, total: int, *, start: float = 0.0) -> float:
    """Linear multiplier before a zero-based optimizer update."""
    if step < 0 or total < 0 or not 0 <= start <= 1:
        raise ValueError("invalid warmup")
    return 1.0 if not total else start + (1 - start) * min(1.0, step / total)
