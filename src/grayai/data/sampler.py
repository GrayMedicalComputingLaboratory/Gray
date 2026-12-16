"""GrayAI data sampler utilities."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import WeightedRandomSampler


def weighted_sampler(
    weights: Sequence[float], *, count: int | None = None, seed: int = 0
) -> WeightedRandomSampler:
    """Sample with replacement from nonnegative weights. At least one weight must be positive.

    Args:
        weights: One finite nonnegative weight per sample, with at least one positive weight.
        count: Draws with replacement per epoch. Defaults to the sample count.
        seed: Random seed for reproducing the draw order.

    Returns:
        A WeightedRandomSampler drawing count indices with replacement, defaulting to
        len(weights) draws.
    """
    w = torch.as_tensor(weights, dtype=torch.double)
    if w.ndim != 1 or not w.isfinite().all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("invalid weights")
    return WeightedRandomSampler(
        w.tolist(),
        len(w) if count is None else count,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def balanced_sampler(labels: Sequence[Any], *, seed: int = 0) -> WeightedRandomSampler:
    """Build a class-balanced sampler drawing as many items as there are labels.

    Args:
        labels: One class label per sample. Sampling weights are inversely proportional to class
            frequency.
        seed: Random seed for reproducing the draw order.

    Returns:
        A WeightedRandomSampler drawing len(labels) indices with replacement using inverse class
        frequencies.
    """
    counts = Counter(labels)
    return weighted_sampler([1 / counts[x] for x in labels], seed=seed)


class BalancedSampler(WeightedRandomSampler):
    """Sample with replacement using inverse class frequencies.

    Args:
        labels: One class label per sample. Sampling weights are inversely proportional to class
            frequency.
        seed: Random seed for reproducing the draw order.
        count: Draws with replacement per epoch. Defaults to the sample count.
    """

    def __init__(self, labels: Sequence[Any], *, seed: int = 0, count: int | None = None):
        counts = Counter(labels)
        if not counts:
            raise ValueError("empty labels")
        super().__init__(
            [1 / counts[x] for x in labels],
            len(labels) if count is None else count,
            True,
            generator=torch.Generator().manual_seed(seed),
        )


def hard_negatives(scores: Tensor, negative_mask: Tensor, k: int) -> Tensor:
    """Select the k highest-scoring negatives under a boolean mask. Ties keep their original order.

    Args:
        scores: One-dimensional scores. Higher-scoring negatives are selected first.
        negative_mask: Boolean mask shaped like scores. True selects a candidate negative.
        k: Number to select, from zero to the number of eligible negatives.

    Returns:
        An int64 vector [k] of original indices ordered by descending score, preserving input
        order for ties.
    """
    if scores.ndim != 1 or scores.shape != negative_mask.shape or negative_mask.dtype != torch.bool:
        raise ValueError("expected 1D scores and boolean mask")
    idx = negative_mask.nonzero().flatten()
    if not 0 <= k <= len(idx):
        raise ValueError("insufficient negatives")
    return idx[scores.detach()[idx].argsort(descending=True, stable=True)[:k]]
