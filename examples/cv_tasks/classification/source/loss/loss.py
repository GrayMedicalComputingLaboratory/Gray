"""Classification loss entrypoint."""
from __future__ import annotations

from typing import Any

import torch


def build_loss(config: dict[str, Any]):
    """Build the configured classification loss."""
    """Build the configured classification loss."""
    name = str(config.get("loss", {}).get("name", "cross_entropy")).lower()
    if name in {"cross_entropy", "ce"}:
        return torch.nn.CrossEntropyLoss()
    if name in {"bce", "bce_with_logits"}:
        return torch.nn.BCEWithLogitsLoss()
    raise ValueError(f"unsupported classification loss: {name}")
