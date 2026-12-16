"""GrayAI optim factory utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch


def create_optimizer(
    name: str | Callable, params: Iterable, **kwargs: Any
) -> torch.optim.Optimizer:
    """Create Adam, AdamW or SGD by name, or pass a constructor. Extra arguments go to the
    constructor.

    Args:
        name: Optimizer name adam, adamw or sgd, or a custom constructor.
        params: Model parameters or parameter groups to optimize, such as model.parameters().
        **kwargs: Optimizer constructor options such as lr and weight_decay.

    Returns:
        An initialized optimizer bound to the supplied parameters or groups.
    """
    choices = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    ctor = choices[name.lower()] if isinstance(name, str) else name
    return ctor(params, **kwargs)


def create_scheduler(name: str | Callable, optimizer: torch.optim.Optimizer, **kwargs: Any) -> Any:
    """Bind a step, cosine, plateau or linear scheduler to an optimizer, or supply a constructor.

    Args:
        name: Scheduler name step, cosine, plateau or linear, or a custom constructor.
        optimizer: Optimizer whose group learning rates the scheduler controls.
        **kwargs: Scheduler options such as step_size for step or T_max for cosine.

    Returns:
        The scheduler instance bound to the given optimizer.
    """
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
    """Linear multiplier before a zero-based optimizer update.

    Args:
        step: Steps completed. The factor stays at one from total onward.
        total: Linear warmup duration in steps. Zero returns one immediately.
        start: Initial learning rate multiplier in [0, 1].

    Returns:
        A floating-point multiplier, equal to 1.0 once warmup ends or when total is zero.
    """
    if step < 0 or total < 0 or not 0 <= start <= 1:
        raise ValueError("invalid warmup")
    return 1.0 if not total else start + (1 - start) * min(1.0, step / total)
