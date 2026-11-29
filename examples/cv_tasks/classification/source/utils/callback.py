"""Training callbacks for checkpointing, early stopping, SWA and EMA."""

from __future__ import annotations

import copy
from collections.abc import MutableMapping
from math import isfinite
from pathlib import Path
from typing import Any

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim.swa_utils import AveragedModel, SWALR


def early_stop(
    score: float,
    state: MutableMapping[str, Any],
    *,
    patience: int,
    mode: str = "max",
    min_delta: float = 0.0,
) -> bool:
    """Update early-stopping state and report whether training should stop."""
    if mode not in {"min", "max"}:
        raise ValueError("mode must be 'min' or 'max'")
    if patience < 1:
        raise ValueError("patience must be at least 1")
    if min_delta < 0 or not isfinite(min_delta) or not isfinite(float(score)):
        raise ValueError("score and min_delta must be finite; min_delta must be non-negative")
    best = state.get("best_score")
    improved = best is None or (
        score > best + min_delta if mode == "max" else score < best - min_delta
    )
    if improved:
        state["best_score"] = float(score)
        state["bad_epochs"] = 0
    else:
        state["bad_epochs"] = int(state.get("bad_epochs", 0)) + 1
    return state["bad_epochs"] >= patience


def save_checkpoint(
    path: str | Path, model: torch.nn.Module, config: dict[str, Any], **state: Any
) -> None:
    """Save model weights and optional training state to a checkpoint."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "model_config": config.get("model", {}), **state},
        destination,
    )


class SWA:
    """Manage PyTorch stochastic weight averaging and BatchNorm recalibration."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        learning_rate: float,
        anneal_epochs: int = 5,
        anneal_strategy: str = "cos",
    ) -> None:
        """Initialize SWA model and scheduler from a project model."""
        if learning_rate <= 0 or anneal_epochs < 0:
            raise ValueError("SWA learning_rate must be positive and anneal_epochs non-negative")
        if anneal_strategy not in {"cos", "linear"}:
            raise ValueError("anneal_strategy must be 'cos' or 'linear'")
        self.model = AveragedModel(model)
        self.scheduler = SWALR(
            optimizer,
            swa_lr=learning_rate,
            anneal_epochs=anneal_epochs,
            anneal_strategy=anneal_strategy,
        )

    def update(self, model: torch.nn.Module) -> None:
        """Add the latest model weights to SWA and advance its scheduler."""
        self.model.update_parameters(model)
        self.scheduler.step()

    @torch.no_grad()
    def update_batch_norm(self, loader, device: torch.device | str) -> None:
        """Recompute averaged-model BatchNorm stats using project batches."""
        from model.model import forward_model
        from utils.utils import move_to_device

        layers = [layer for layer in self.model.modules() if isinstance(layer, _BatchNorm)]
        if not layers:
            return
        momenta = [layer.momentum for layer in layers]
        for layer in layers:
            layer.reset_running_stats()
            layer.momentum = None
        self.model.eval()
        for layer in layers:
            layer.train()
        try:
            for batch in loader:
                images = move_to_device(batch["image"], torch.device(device))
                targets = move_to_device(batch.get("target"), torch.device(device))
                forward_model(self.model, images, targets)
        finally:
            for layer, momentum in zip(layers, momenta):
                layer.momentum = momentum
            self.model.eval()


class EMA:
    """Maintain an exponential moving average of model parameters and buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        """Create an evaluation copy initialized from the source model."""
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in the range [0, 1)")
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval()
        self.updates = 0
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """Update parameters by EMA and copy buffers such as BatchNorm stats."""
        source_parameters = dict(model.named_parameters())
        for name, averaged in self.model.named_parameters():
            averaged.lerp_(source_parameters[name].detach().to(averaged.device), 1.0 - self.decay)
        source_buffers = dict(model.named_buffers())
        for name, averaged in self.model.named_buffers():
            averaged.copy_(source_buffers[name].detach().to(averaged.device))
        self.updates += 1
