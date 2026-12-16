"""GrayAI losses segmentation utilities."""

from __future__ import annotations

from torch import Tensor, nn

from .functional import dice_loss


class DiceLoss(nn.Module):
    """Soft Dice loss for independent segmentation channels."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return dice_loss(logits, targets, smooth=self.smooth)
