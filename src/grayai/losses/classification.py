"""GrayAI losses classification utilities."""

from __future__ import annotations

from torch import Tensor, nn

from .functional import focal_loss


class FocalLoss(nn.Module):
    """Multiclass focal loss for logits and integer targets.

    Args:
        gamma: Nonnegative focusing exponent. Higher values reduce the weight of easy examples.
        reduction: Use none for elementwise losses, sum for their total, or mean for their
            average.
    """

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma, self.reduction = gamma, reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute focal loss using the configured reduction.

        Args:
            logits: Class scores before softmax, typically [N, C] or [N, C, …].
            targets: Cross-entropy targets as integer indices without the class axis or
                probabilities shaped like logits.

        Returns:
            A tensor [N, ...] for reduction='none', otherwise a scalar sum or mean.
        """
        return focal_loss(logits, targets, gamma=self.gamma, reduction=self.reduction)
