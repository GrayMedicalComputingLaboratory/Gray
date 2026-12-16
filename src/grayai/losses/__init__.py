"""Differentiable losses for external predictions and targets."""

from .classification import FocalLoss
from .composition import MultiTaskLoss, combine_losses
from .functional import (
    contrastive_loss,
    dice_loss,
    focal_loss,
    giou_loss,
    reduce_loss,
    triplet_loss,
)
from .segmentation import DiceLoss

__all__ = [
    "DiceLoss",
    "FocalLoss",
    "MultiTaskLoss",
    "combine_losses",
    "contrastive_loss",
    "dice_loss",
    "focal_loss",
    "giou_loss",
    "reduce_loss",
    "triplet_loss",
]
