"""Task-aware metric initialization for classification, segmentation and detection."""

from __future__ import annotations

from typing import Any

import torch


def build_metrics(config: dict[str, Any]):
    task = str(config.get("task", "classification"))

    def metric_fn(outputs, targets, current_task: str = task) -> dict[str, float]:
        if targets is None or current_task == "detection":
            return {}
        if current_task == "classification":
            return {
                "accuracy": float((outputs.argmax(1) == targets).float().mean().item())
            }
        if current_task == "segmentation":
            prediction = (
                (torch.sigmoid(outputs) > 0.5).float()
                if outputs.shape[1] == 1
                else outputs.argmax(1, keepdim=True).float()
            )
            target = targets.float()
            if target.ndim == prediction.ndim - 1:
                target = target.unsqueeze(1)
            intersection = (prediction * target).sum()
            denominator = prediction.sum() + target.sum()
            return {
                "dice": float(((2 * intersection + 1e-6) / (denominator + 1e-6)).item())
            }
        return {}

    return metric_fn
