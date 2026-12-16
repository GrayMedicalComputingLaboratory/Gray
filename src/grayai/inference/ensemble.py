"""GrayAI inference ensemble utilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from .serialization import predictions


def blend(
    outputs: Sequence[Tensor], *, space: str, weights: Sequence[float] | None = None
) -> Tensor:
    """Blend aligned predictions using normalized weights.

    Args:
        outputs: Nonempty sequence of floating-point tensors with identical shape, dtype and
            device.
        space: Choose logits, probabilities or values. Averaging uses the supplied scale
            directly. Probabilities must be in [0, 1].
        weights: One finite nonnegative weight per input with a positive sum. Weights are
            normalized and default to equal shares.

    Returns:
        The weighted mean tensor in the original score space, with the same shape, dtype and
        device as the aligned predictions.
    """
    if not outputs or space not in {"logits", "probabilities", "values"}:
        raise ValueError("invalid inputs")
    x = outputs[0]
    if not x.is_floating_point() or any(
        (t.shape, t.dtype, t.device) != (x.shape, x.dtype, x.device) for t in outputs
    ):
        raise ValueError("incompatible predictions")
    if space == "probabilities" and any(not ((t >= 0) & (t <= 1)).all() for t in outputs):
        raise ValueError("probabilities outside [0,1]")
    w = torch.tensor(
        [1.0] * len(outputs) if weights is None else weights,
        device=x.device,
        dtype=torch.float64 if x.dtype == torch.float64 else torch.float32,
    )
    if w.shape != (len(outputs),) or not w.isfinite().all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("invalid weights")
    return torch.tensordot(w / w.sum(), torch.stack(tuple(outputs)).to(w.dtype), dims=1).to(x.dtype)


def ensemble(
    records: Sequence[dict[str, Any]], *, weights: Sequence[float] | None = None
) -> dict[str, Any]:
    """Align prediction records by sample ID before weighted blending. Class order and score space
    must match.

    Args:
        records: Prediction records with matching ID sets, class order and score space. Rows are
            aligned to the first record.
        weights: One finite nonnegative weight per input with a positive sum. Weights are
            normalized and default to equal shares.

    Returns:
        A prediction record in the first record's ID order with blended values and provenance set
        to 'ensemble'.
    """
    if not records:
        raise ValueError("empty ensemble")
    first = records[0]
    outputs = []
    for r in records:
        predictions(**r)
        idx = {key: i for i, key in enumerate(r["ids"])}
        if (
            set(first["ids"]) != idx.keys()
            or first["classes"] != r["classes"]
            or first["space"] != r["space"]
        ):
            raise ValueError("incompatible records")
        outputs.append(r["values"][[idx[key] for key in first["ids"]]])
    return predictions(
        first["ids"],
        blend(outputs, weights=weights, space=first["space"]),
        space=first["space"],
        classes=first["classes"],
        provenance="ensemble",
    )


class ModelEnsemble:
    """Combine the outputs of external callables operating on the same batch.

    Args:
        predictors: Predictors receiving the same batch. Their outputs must match in shape, dtype
            and device.
        space: Choose logits, probabilities or values. Averaging uses the supplied scale
            directly. Probabilities must be in [0, 1].
        weights: One finite nonnegative weight per input with a positive sum. Weights are
            normalized and default to equal shares.
    """

    def __init__(
        self,
        predictors: Sequence[Callable[[Tensor], Tensor]],
        *,
        space: str = "logits",
        weights: Sequence[float] | None = None,
    ):
        if not predictors:
            raise ValueError("no predictors")
        self.predictors = tuple(predictors)
        self.space, self.weights = space, weights

    @torch.inference_mode()
    def __call__(self, batch: Tensor) -> Tensor:
        """Blend aligned predictions using normalized weights.

        Args:
            batch: Input batch passed unchanged to each predictor.

        Returns:
            The weighted mean tensor in the original score space, with the same shape, dtype and
            device as the aligned predictions.
        """
        return blend([fn(batch) for fn in self.predictors], space=self.space, weights=self.weights)


def vote(labels: Tensor) -> Tensor:
    """Majority vote across dimension zero. Smallest class ID wins ties.

    Args:
        labels: Nonnegative int64 class indices shaped [models, samples, …]. Voting takes the
            mode along axis zero.

    Returns:
        An int64 tensor of shape labels.shape[1:] with the most frequent label at each position.
    """
    if labels.ndim < 2 or not len(labels) or labels.dtype != torch.long or (labels < 0).any():
        raise ValueError("expected nonnegative int64 votes")
    return labels.mode(dim=0).values
