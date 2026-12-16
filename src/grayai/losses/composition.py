"""GrayAI losses composition utilities."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def combine_losses(losses: dict[str, Tensor], weights: dict[str, float]) -> Tensor:
    """Compute a weighted sum by name. Loss and weight keys must match exactly.

    Args:
        losses: Nonempty dictionary of named, same-shaped loss tensors.
        weights: Multiplier for each loss. Keys must exactly match losses.

    Returns:
        A weighted sum tensor with the same shape as each input loss.
    """
    if not losses or losses.keys() != weights.keys():
        raise ValueError("loss names do not match")
    return torch.stack([x * weights[k] for k, x in losses.items()]).sum(0)


class MultiTaskLoss(nn.Module):
    """Learn a log variance per scalar objective, in fixed task order.

    Args:
        tasks: Positive task count. One log variance is learned per task.
    """

    def __init__(self, tasks: int):
        super().__init__()
        if tasks < 1:
            raise ValueError("empty tasks")
        self.log_variance = nn.Parameter(torch.zeros(tasks))

    def forward(self, losses: Tensor) -> Tensor:
        """Combine the ordered task losses.

        Args:
            losses: Vector of length tasks containing one scalar loss per task in a consistent
                order.

        Returns:
            A scalar tensor combining all tasks using their learned log variances.
        """
        if losses.shape != self.log_variance.shape:
            raise ValueError("expected one scalar per task")
        return (losses * (-self.log_variance).exp() + self.log_variance).sum()
