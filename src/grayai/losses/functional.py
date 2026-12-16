"""GrayAI losses functional utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def reduce_loss(values: Tensor, *, weight: Tensor | None = None, reduction: str = "mean") -> Tensor:
    """Weighted mean divides by broadcast weight sum. All masked yields zero."""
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
    """Multiclass logits [N,C,...] and integer labels [N,...]."""
    if gamma < 0:
        raise ValueError("negative gamma")
    ce = F.cross_entropy(logits, targets, reduction="none")
    return reduce_loss((-torch.expm1(-ce)).pow(gamma) * ce, reduction=reduction)


def dice_loss(logits: Tensor, targets: Tensor, *, smooth: float = 1.0) -> Tensor:
    """Binary or multilabel segmentation [N,C,*spatial]."""
    if logits.shape != targets.shape or logits.ndim < 3 or smooth <= 0:
        raise ValueError("invalid segmentation inputs")
    p = logits.sigmoid().flatten(2)
    y = targets.flatten(2)
    return reduce_loss(1 - (2 * (p * y).sum(-1) + smooth) / (p.sum(-1) + y.sum(-1) + smooth))


def giou_loss(boxes: Tensor, targets: Tensor) -> Tensor:
    """Aligned xyxy boxes of shape [N,4]."""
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
    """Symmetric paired InfoNCE for aligned [N,D] embeddings."""
    if left.shape != right.shape or left.ndim != 2 or not len(left) or temperature <= 0:
        raise ValueError("invalid paired input")
    scores = F.normalize(left) @ F.normalize(right).T / temperature
    labels = torch.arange(len(left), device=left.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2


def triplet_loss(
    anchor: Tensor, positive: Tensor, negative: Tensor, *, margin: float = 0.2
) -> Tensor:
    """Cosine-distance triplet loss with caller-selected negatives."""
    if margin < 0 or anchor.shape != positive.shape or anchor.shape != negative.shape:
        raise ValueError("invalid triplets")
    return reduce_loss(
        F.relu(
            F.cosine_similarity(anchor, negative, dim=-1)
            - F.cosine_similarity(anchor, positive, dim=-1)
            + margin
        )
    )
