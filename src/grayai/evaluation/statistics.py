"""GrayAI evaluation statistics utilities."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence

from grayai.utils import optional


def summarize(values: Iterable[float]) -> dict[str, float]:
    """Summarize finite observations by mean, median, population standard deviation and extrema.

    Args:
        values: Nonempty finite observations for the mean, median, population standard deviation
            and extrema.

    Returns:
        A dictionary with mean, median, std (population), minimum and maximum.
    """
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
    """Pair experiment results by key and summarize the differences after minus before.

    Args:
        before: Baseline measurements indexed by pairing key.
        after: New measurements with matching keys. Differences are computed as after − before.

    Returns:
        The mean, median, population std, minimum and maximum of paired differences after[key] -
        before[key].
    """
    if before.keys() != after.keys():
        raise ValueError("unpaired experiments")
    return summarize(after[k] - before[k] for k in before)


def confidence_interval(values: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    """Estimate a two-sided Student t interval for the mean from at least two observations.

    Args:
        values: At least two observations for a Student’s t interval around the mean.
        confidence: Confidence level strictly between zero and one, for example 0.95 for 95%.

    Returns:
        A pair (lower, upper) of Student's t confidence limits for the mean.
    """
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
