"""Fold and prediction analysis with user-defined objectives."""

from .analysis import calibrate, compare_predictions, error_cases, find_threshold
from .folds import OOFCollector, assemble_oof, cross_validation
from .statistics import compare_experiments, confidence_interval, summarize

__all__ = [
    "OOFCollector",
    "assemble_oof",
    "calibrate",
    "compare_experiments",
    "compare_predictions",
    "confidence_interval",
    "cross_validation",
    "error_cases",
    "find_threshold",
    "summarize",
]
