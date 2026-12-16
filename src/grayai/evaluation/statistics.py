"""GrayAI evaluation statistics utilities."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence

from grayai.utils import optional


def summarize(values: Iterable[float]) -> dict[str, float]:
    items = list(values)
    if not items or not all(map(math.isfinite, items)):
        raise ValueError("missing or nonfinite observations")
    return {
        "mean": statistics.fmean(items),
        "median": statistics.median(items),
        "std": statistics.pstdev(items),
        "minimum": min(items),
        "maximum": max(items),
    }


def compare_experiments(
    before: Mapping[str, float], after: Mapping[str, float]
) -> dict[str, float]:
    if before.keys() != after.keys():
        raise ValueError("unpaired experiments")
    return summarize(after[k] - before[k] for k in before)


def confidence_interval(values: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    if len(values) < 2 or not 0 < confidence < 1:
        raise ValueError("invalid confidence interval")
    stats = optional("scipy.stats", "evaluation")
    radius = (
        float(stats.t.ppf((1 + confidence) / 2, len(values) - 1))
        * statistics.stdev(values)
        / math.sqrt(len(values))
    )
    center = statistics.fmean(values)
    return center - radius, center + radius
