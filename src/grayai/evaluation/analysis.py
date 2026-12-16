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
    """Evaluate caller-supplied objective. Ties choose the lowest threshold.

    Args:
        scores: Scores to binarize. Values at or above the threshold count as positive.
        candidates: One or more finite thresholds to compare. Ties favor the smallest threshold.
        objective: Scoring function mapping a Boolean prediction tensor to a finite scalar.
        maximize: Select the highest score when True or the lowest when False.

    Returns:
        The pair (best_threshold, objective_value) evaluated with scores >= best_threshold.
    """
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
    """Isotonic calibration on a disjoint held-out binary dataset.

    Args:
        scores: Raw scores in fit_ids order for fitting isotonic regression.
        labels: Binary labels aligned with the fit scores. Both zero and one must occur.
        query: New scores to calibrate in query_ids order.
        fit_ids: IDs of fitting samples, disjoint from query_ids.
        query_ids: One sample ID per query score, disjoint from fit_ids.

    Returns:
        One calibrated probability per query score, in query order.
    """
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
    """Return IDs where predictions differ from targets, optionally using a custom comparison.

    Args:
        predicted: Model predictions keyed by sample ID.
        expected: Reference values with the same sample IDs as predicted.
        differs: Function taking a prediction and its reference. Return True to flag an error.

    Returns:
        IDs for which differs returns True, in expected order.
    """
    if predicted.keys() != expected.keys():
        raise ValueError("unpaired observations")
    return [k for k in expected if differs(predicted[k], expected[k])]


def compare_predictions(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """Return matching and differing sample IDs without computing scores.

    Args:
        left: First set of predictions keyed by sample ID.
        right: Second prediction set with exactly the same sample IDs as left.

    Returns:
        A pair (matching_ids, differing_ids) in left-hand sample order.
    """
    diff = error_cases(left, right)
    excluded = set(diff)
    return [k for k in left if k not in excluded], diff
