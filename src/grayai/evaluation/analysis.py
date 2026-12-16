"""GrayAI evaluation analysis utilities."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from torch import Tensor

from grayai.utils import optional


def find_threshold(
    scores: Tensor,
    candidates: Iterable[float],
    objective: Callable[[Tensor], float],
    *,
    maximize: bool = True,
) -> tuple[float, float]:
    """Evaluate caller-supplied objective. Ties choose the lowest threshold."""
    pairs = [(t, float(objective(scores >= t))) for t in sorted(set(candidates))]
    if not pairs or not all(math.isfinite(x) for row in pairs for x in row):
        raise ValueError("expected finite thresholds and scores")
    return (max if maximize else min)(pairs, key=lambda pair: pair[1])


def calibrate(
    scores: Sequence[float],
    labels: Sequence[int],
    query: Sequence[float],
    *,
    fit_ids: Sequence[str],
    query_ids: Sequence[str],
) -> list[float]:
    """Isotonic calibration on a disjoint held-out binary dataset."""
    if (
        len(scores) != len(fit_ids)
        or len(query) != len(query_ids)
        or set(fit_ids) & set(query_ids)
        or set(labels) != {0, 1}
    ):
        raise ValueError("invalid or overlapping calibration sets")
    iso = optional("sklearn.isotonic", "evaluation").IsotonicRegression(out_of_bounds="clip")
    return iso.fit(scores, labels).predict(query).tolist()


def error_cases(
    predicted: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    differs: Callable[[Any, Any], bool] = lambda a, b: a != b,
) -> list[str]:
    if predicted.keys() != expected.keys():
        raise ValueError("unpaired observations")
    return [k for k in expected if differs(predicted[k], expected[k])]


def compare_predictions(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """Return matching and differing sample IDs without computing scores."""
    diff = error_cases(left, right)
    excluded = set(diff)
    return [k for k in left if k not in excluded], diff
