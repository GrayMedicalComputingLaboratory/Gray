"""GrayAI data split utilities."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from grayai.utils import optional


def split_indices(
    n: int,
    folds: int = 2,
    *,
    labels: Sequence[Any] | None = None,
    groups: Sequence[Any] | None = None,
    seed: int = 0,
) -> list[list[int]]:
    """Disjoint validation partitions, optionally stratified or grouped.

    Args:
        n: Total samples to partition, indexed from zero to n − 1.
        folds: Number of folds, between 2 and n inclusive.
        labels: One class label per sample for stratification. Each class needs at least folds
            samples.
        groups: Group ID per sample. Each group stays in one fold, with at least folds distinct
            groups required.
        seed: Seed for shuffling samples or groups before splitting.

    Returns:
        One list of zero-based validation indices per fold. Every sample occurs exactly once
        across all folds.
    """
    if not 2 <= folds <= n or any(v is not None and len(v) != n for v in (labels, groups)):
        raise ValueError("invalid sizes")
    if groups is not None and len(set(groups)) < folds:
        raise ValueError("too few groups")
    if labels is not None and min(Counter(labels).values()) < folds:
        raise ValueError("too few examples per class")
    if groups is not None and labels is not None:
        cv = optional("sklearn.model_selection", "evaluation").StratifiedGroupKFold(
            folds, shuffle=True, random_state=seed
        )
        out = [idx.tolist() for _, idx in cv.split(range(n), labels, groups)]
        if any({labels[i] for i in part} != set(labels) for part in out):
            raise ValueError("could not cover every class in each fold")
        return out
    rng = random.Random(seed)
    buckets: dict[Any, list[int]] = defaultdict(list)
    for i in range(n):
        k = groups[i] if groups is not None else (labels[i] if labels is not None else 0)
        buckets[k].append(i)
    units = list(buckets.values())
    rng.shuffle(units)
    result: list[list[int]] = [[] for _ in range(folds)]
    if groups is not None:
        for unit in sorted(units, key=len, reverse=True):
            min(result, key=len).extend(unit)
    else:
        pos = 0
        for unit in units:
            rng.shuffle(unit)
            for i in unit:
                result[pos % folds].append(i)
                pos += 1
    return result


def stratified_split(
    labels: Sequence[Any], *, fraction: float = 0.2, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Return train and holdout indices with every class in both partitions.

    Args:
        labels: Class labels in sample order, with at least two samples per class.
        fraction: Target validation fraction per class, strictly between zero and one.
        seed: Seed for shuffling samples or groups before splitting.

    Returns:
        A pair (train_indices, holdout_indices) of sorted, disjoint index lists.
    """
    if not 0 < fraction < 1 or not labels:
        raise ValueError("invalid split")
    rng = random.Random(seed)
    train, valid = [], []
    buckets = defaultdict(list)
    for i, y in enumerate(labels):
        buckets[y].append(i)
    for bucket in buckets.values():
        if len(bucket) < 2:
            raise ValueError("each class needs two samples")
        rng.shuffle(bucket)
        n = max(1, min(len(bucket) - 1, round(len(bucket) * fraction)))
        valid.extend(bucket[:n])
        train.extend(bucket[n:])
    return sorted(train), sorted(valid)
