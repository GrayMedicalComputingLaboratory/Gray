"""Segmentation model entrypoints."""
from __future__ import annotations

from typing import Any


def build_model(config: dict[str, Any]):
    """Build and return the segmentation model."""
    pass


def forward_model(model, images, targets):
    """Run one segmentation forward pass."""
    return model(images)
