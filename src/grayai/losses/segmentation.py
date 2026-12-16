"""GrayAI losses segmentation utilities."""

from __future__ import annotations

from torch import Tensor, nn

from .functional import dice_loss


class DiceLoss(nn.Module):
    """Soft Dice loss for independent segmentation channels.

    Args:
        smooth: Positive constant added to the Dice numerator and denominator for empty masks.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Evaluate soft Dice loss on aligned logits and masks.

        Args:
            logits: Segmentation scores [N, C, …] with at least one spatial axis. Sigmoid is
                applied internally.
            targets: Per-channel target masks with the same shape as logits.

        Returns:
            A scalar tensor averaging the soft Dice loss over samples and channels.
        """
        return dice_loss(logits, targets, smooth=self.smooth)
