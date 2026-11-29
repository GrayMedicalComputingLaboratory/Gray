"""Segmentation loss entrypoint."""
from __future__ import annotations

from typing import Any

from monai.losses import DiceLoss


def build_loss(config: dict[str, Any]):
    """Build the configured segmentation loss."""
    return DiceLoss(sigmoid=True)
