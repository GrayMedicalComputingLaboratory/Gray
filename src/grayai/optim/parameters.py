"""GrayAI optim parameters utilities."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor

from grayai.utils import map_tensors


def parameter_groups(
    named: Iterable[tuple[str, Tensor]],
    *,
    lr: float,
    layer_ids: dict[str, int] | None = None,
    decay: float = 1.0,
    weight_decay: float = 0.0,
    no_decay: Iterable[str] = (),
) -> list[dict[str, Any]]:
    items = list(named)
    names = {n for n, _ in items}
    layers = layer_ids if layer_ids is not None else dict.fromkeys(names, 0)
    excluded = set(no_decay)
    if not items or len(names) != len(items) or len({id(p) for _, p in items}) != len(items):
        raise ValueError("empty or duplicated parameter")
    if (
        layers.keys() != names
        or not excluded <= names
        or min(layers.values()) < 0
        or not 0 < decay <= 1
        or min(lr, weight_decay) < 0
    ):
        raise ValueError("invalid group policy")
    groups: dict[tuple[int, float], dict[str, Any]] = {}
    last = max(layers.values())
    for name, p in items:
        level = layers[name]
        wd = 0.0 if name in excluded else weight_decay
        groups.setdefault(
            (level, wd), {"params": [], "lr": lr * decay ** (last - level), "weight_decay": wd}
        )["params"].append(p)
    return list(groups.values())


def move_optimizer_state_(optimizer: torch.optim.Optimizer, device: str) -> None:
    for key, value in optimizer.state.items():
        optimizer.state[key] = map_tensors(value, lambda t: t.to(device))
