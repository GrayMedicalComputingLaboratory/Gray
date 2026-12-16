"""GrayAI visualization attribution utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from grayai.utils import optional


@torch.no_grad()
def grad_cam(activations: Tensor, gradients: Tensor) -> Tensor:
    """Compute nonnegative [N,H,W] maps from aligned NCHW tensors."""
    if activations.shape != gradients.shape or activations.ndim != 4:
        raise ValueError("expected aligned NCHW")
    return (activations * gradients.mean((-2, -1), keepdim=True)).sum(1).relu()


def graph(edges: Sequence[tuple[str, str]]) -> Any:
    result = optional("graphviz", "graph").Digraph()
    for start, end in edges:
        result.edge(start, end)
    return result
