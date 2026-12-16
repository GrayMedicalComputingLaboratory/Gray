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
    """Group parameters by layer ID and weight decay. Lower layer IDs receive more learning-rate
    decay. Duplicate parameters are rejected.

    Args:
        named: Nonempty name and tensor pairs. Both names and tensors must be unique.
        lr: Nonnegative base learning rate for the highest layer.
        layer_ids: Nonnegative layer index for every parameter name. All default to layer zero.
        decay: Learning rate multiplier per layer below the highest, in (0, 1].
        weight_decay: Nonnegative weight decay applied to parameter groups.
        no_decay: Exact names from named to exempt from weight decay.

    Returns:
        A list of optimizer groups with params, lr and weight_decay for each layer and decay
        policy.
    """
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
    """Move tensors nested in optimizer state to a target device in place.

    Args:
        optimizer: Optimizer whose state tensors will be moved in place.
        device: Destination device for tensors, such as cpu or cuda:0.

    Returns:
        None. Replaces nested tensors in optimizer.state with tensors on the target device.
    """
    for key, value in optimizer.state.items():
        optimizer.state[key] = map_tensors(value, lambda t: t.to(device))
