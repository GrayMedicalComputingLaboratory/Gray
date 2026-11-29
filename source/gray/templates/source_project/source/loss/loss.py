"""Task-aware loss initialization for classification, segmentation and detection."""

from __future__ import annotations

from typing import Any

import torch


def build_loss(config: dict[str, Any]):
    task = str(config.get("task", "classification"))
    name = str(
        config.get("loss", {}).get(
            "name", "cross_entropy" if task == "classification" else "bce_with_logits"
        )
    ).lower()
    if name in {"cross_entropy", "ce"}:
        module = torch.nn.CrossEntropyLoss()
    elif name in {"bce", "bce_with_logits"}:
        module = torch.nn.BCEWithLogitsLoss()
    elif name == "mse":
        module = torch.nn.MSELoss()
    else:
        raise ValueError(f"unsupported loss: {name}")

    def loss_fn(outputs, targets, current_task: str = task):
        if current_task == "detection" and isinstance(outputs, dict):
            return sum(outputs.values())
        if targets is None:
            raise ValueError("training batches must contain target")
        return module(outputs, targets)

    return loss_fn
