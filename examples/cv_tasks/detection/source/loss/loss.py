"""Detection loss entrypoint."""
from __future__ import annotations

from typing import Any


def build_loss(config: dict[str, Any]):
    """Build the detection loss from the model loss dictionary."""
    def loss_fn(outputs, targets):
        """Sum the losses returned by a detection model."""
        if not isinstance(outputs, dict):
            raise TypeError("detection training expects a loss dictionary")
        return sum(outputs.values())

    return loss_fn
