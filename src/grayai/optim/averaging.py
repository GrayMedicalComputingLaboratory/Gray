"""GrayAI optim averaging utilities."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


class TensorAverage:
    """SWA when decay is None, otherwise EMA. Copy integer buffers verbatim."""

    def __init__(self, decay: float | None = None):
        if decay is not None and not 0 <= decay < 1:
            raise ValueError("invalid decay")
        self.decay = decay
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.values: dict[str, Tensor] = {}

    @torch.no_grad()
    def update(self, state: dict[str, Tensor]) -> None:
        if not state or (
            self.count
            and (
                state.keys() != self.values.keys()
                or any(
                    (x.shape, x.dtype, x.device)
                    != (self.values[k].shape, self.values[k].dtype, self.values[k].device)
                    for k, x in state.items()
                )
            )
        ):
            raise ValueError("state mismatch")
        rate = 1 / (self.count + 1) if self.decay is None else 1 - self.decay
        for k, x in state.items():
            if self.count and (x.is_floating_point() or x.is_complex()):
                self.values[k].lerp_(x, rate)
            else:
                self.values[k] = x.detach().clone()
        self.count += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "values": {k: x.clone() for k, x in self.values.items()},
            "count": self.count,
            "decay": self.decay,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        n, values = state["count"], state["values"]
        if (
            state["decay"] != self.decay
            or not isinstance(n, int)
            or n < 0
            or bool(n) != bool(values)
            or not all(isinstance(v, Tensor) for v in values.values())
        ):
            raise ValueError("invalid average")
        self.values = {k: v.detach().clone() for k, v in values.items()}
        self.count = n


class ModelEMA(TensorAverage):
    """Maintain detached, exponentially averaged named tensors after successful updates."""

    def __init__(self, decay: float = 0.999):
        super().__init__(decay)


class SWA(TensorAverage):
    """Maintain the unweighted running average over supplied parameter snapshots."""

    def __init__(self):
        super().__init__(None)
