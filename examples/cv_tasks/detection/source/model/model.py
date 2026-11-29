"""Detection model entrypoints."""
from __future__ import annotations

from typing import Any


def build_model(config: dict[str, Any]):
    """Build and return the detection model."""
    pass


def forward_model(model, images, targets):
    """Run one detection forward pass with target annotations."""
    return model(images, targets)
