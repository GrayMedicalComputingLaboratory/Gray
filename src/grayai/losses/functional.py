"""GrayAI losses functional utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def reduce_loss(values: Tensor, *, weight: Tensor | None = None, reduction: str = "mean") -> Tensor:
    """Weighted mean divides by broadcast weight sum. All masked yields zero.

    Args:
        values: Tensor of elementwise losses before reduction.
        weight: Nonnegative weights broadcastable to values. The weighted mean uses their
            expanded sum.
        reduction: Use none for elementwise losses, sum for their total, or mean for their
            average.

    Returns:
        The elementwise tensor for 'none', or a scalar tensor for 'sum' or 'mean'.
    """
    if weight is not None:
        weight = weight.expand_as(values)
        if (weight < 0).any():
            raise ValueError("negative weight")
        values = values * weight
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction != "mean":
        raise ValueError(reduction)
    if weight is None:
        return values.sum() / max(values.numel(), 1)
    denom = weight.sum()
    return values.sum() / torch.where(denom > 0, denom, torch.ones_like(denom))


def focal_loss(
    logits: Tensor, targets: Tensor, *, gamma: float = 2.0, reduction: str = "mean"
) -> Tensor:
    """Multiclass logits [N,C,...] and integer labels [N,...].

    Args:
        logits: Class scores before softmax, typically [N, C] or [N, C, …].
        targets: Cross-entropy targets as integer indices without the class axis or probabilities
            shaped like logits.
        gamma: Nonnegative focusing exponent. Higher values reduce the weight of easy examples.
        reduction: Use none for elementwise losses, sum for their total, or mean for their
            average.

    Returns:
        A tensor [N, ...] for reduction='none', otherwise a scalar sum or mean.
    """
    if gamma < 0:
        raise ValueError("negative gamma")
    ce = F.cross_entropy(logits, targets, reduction="none")
    return reduce_loss((-torch.expm1(-ce)).pow(gamma) * ce, reduction=reduction)


def dice_loss(logits: Tensor, targets: Tensor, *, smooth: float = 1.0) -> Tensor:
    """Binary or multilabel segmentation [N,C,*spatial].

    Args:
        logits: Segmentation scores [N, C, …] with at least one spatial axis. Sigmoid is applied
            internally.
        targets: Per-channel target masks with the same shape as logits.
        smooth: Positive constant added to the Dice numerator and denominator for empty masks.

    Returns:
        A scalar tensor averaging the soft Dice loss over samples and channels.
    """
    if logits.shape != targets.shape or logits.ndim < 3 or smooth <= 0:
        raise ValueError("invalid segmentation inputs")
    p = logits.sigmoid().flatten(2)
    y = targets.flatten(2)
    return reduce_loss(1 - (2 * (p * y).sum(-1) + smooth) / (p.sum(-1) + y.sum(-1) + smooth))


def giou_loss(boxes: Tensor, targets: Tensor) -> Tensor:
    """Aligned xyxy boxes of shape [N,4].

    Args:
        boxes: Predicted boxes [N, 4] in x1, y1, x2, y2 order with positive width and height.
        targets: Ground-truth boxes paired row by row with boxes, using the same shape and
            coordinate order.

    Returns:
        A scalar tensor containing mean GIoU loss across aligned pairs.
    """
    if boxes.shape != targets.shape or boxes.ndim != 2 or boxes.size(-1) != 4:
        raise ValueError("expected aligned boxes")
    a, b = boxes.chunk(2, -1)
    c, d = targets.chunk(2, -1)
    if (b <= a).any() or (d <= c).any():
        raise ValueError("nonpositive box area")
    inter = (torch.minimum(b, d) - torch.maximum(a, c)).clamp_min(0).prod(-1)
    union = (b - a).prod(-1) + (d - c).prod(-1) - inter
    enclosing = (torch.maximum(b, d) - torch.minimum(a, c)).prod(-1)
    return reduce_loss(1 - inter / union + (enclosing - union) / enclosing)


def contrastive_loss(left: Tensor, right: Tensor, *, temperature: float = 0.1) -> Tensor:
    """Symmetric paired InfoNCE for aligned [N,D] embeddings.

    Args:
        left: First set of embeddings [N, D] with N greater than zero.
        right: Second embedding set shaped like left. Matching rows form positive pairs.
        temperature: Positive divisor for cosine similarities. Lower values sharpen the
            distribution.

    Returns:
        A scalar tensor averaging both directions of the contrastive objective.
    """
    if left.shape != right.shape or left.ndim != 2 or not len(left) or temperature <= 0:
        raise ValueError("invalid paired input")
    scores = F.normalize(left) @ F.normalize(right).T / temperature
    labels = torch.arange(len(left), device=left.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2


def triplet_loss(
    anchor: Tensor, positive: Tensor, negative: Tensor, *, margin: float = 0.2
) -> Tensor:
    """Cosine-distance triplet loss with caller-selected negatives.

    Args:
        anchor: Anchor embeddings with features on the last axis.
        positive: Positive embeddings paired with anchor and matching its shape.
        negative: Negative embeddings paired with anchor and matching its shape.
        margin: Nonnegative gap required between positive and negative cosine similarities.

    Returns:
        A scalar tensor containing the mean margin loss across triplets.
    """
    if margin < 0 or anchor.shape != positive.shape or anchor.shape != negative.shape:
        raise ValueError("invalid triplets")
    return reduce_loss(
        F.relu(
            F.cosine_similarity(anchor, negative, dim=-1)
            - F.cosine_similarity(anchor, positive, dim=-1)
            + margin
        )
    )
