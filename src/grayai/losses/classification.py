"""GrayAI losses classification utilities."""

from __future__ import annotations

from torch import Tensor, nn

from .functional import focal_loss


class FocalLoss(nn.Module):
    """Multiclass focal loss for logits and integer targets."""

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma, self.reduction = gamma, reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return focal_loss(logits, targets, gamma=self.gamma, reduction=self.reduction)
