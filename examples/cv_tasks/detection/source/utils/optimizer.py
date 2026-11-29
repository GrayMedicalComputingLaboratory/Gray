"""String-controlled optimizers and timm learning-rate schedulers."""

from __future__ import annotations

from typing import Any

import torch


def build_optimizer(
    model: torch.nn.Module, config: dict[str, Any]
) -> torch.optim.Optimizer:
    """Build an optimizer selected by configuration name."""
    options = config.get("optimizer", config.get("training", {}).get("optimizer", {}))
    name = str(options.get("name", "adamw")).lower()
    kwargs = {key: value for key, value in options.items() if key != "name"}
    kwargs.setdefault("lr", float(config["training"].get("learning_rate", 1e-3)))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **kwargs)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), **kwargs)
    if name == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), **kwargs)
    if name == "adagrad":
        return torch.optim.Adagrad(model.parameters(), **kwargs)
    if name == "lion":
        try:
            from timm.optim import Lion
        except ImportError as error:
            raise ImportError("optimizer lion requires timm") from error
        return Lion(model.parameters(), **kwargs)
    raise ValueError(f"unsupported optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    """Build a timm scheduler with a PyTorch fallback."""
    options = dict(config.get("scheduler", {}))
    name = str(options.pop("name", "cosine")).lower()
    if name in {"none", "constant"}:
        return None
    try:
        from timm.scheduler import create_scheduler_v2

        options.setdefault("sched", name)
        options.setdefault("epochs", int(config["training"].get("epochs", 1)))
        scheduler, _ = create_scheduler_v2(optimizer, **options)
        return scheduler
    except (ImportError, TypeError):
        if name == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=int(options.get("decay_epochs", 10)),
                gamma=float(options.get("decay_rate", 0.1)),
            )
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(config["training"].get("epochs", 1))
        )
