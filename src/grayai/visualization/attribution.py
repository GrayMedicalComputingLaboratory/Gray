"""GrayAI visualization attribution utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from grayai.utils import optional


@torch.no_grad()
def grad_cam(activations: Tensor, gradients: Tensor) -> Tensor:
    """Compute nonnegative [N,H,W] maps from aligned NCHW tensors.

    Args:
        activations: Target layer feature maps in [N, C, H, W] layout.
        gradients: Gradients of the target score with respect to the feature maps, shaped like
            activations.

    Returns:
        A nonnegative tensor [N, H, W] with one unnormalized activation map per sample.
    """
    if activations.shape != gradients.shape or activations.ndim != 4:
        raise ValueError("expected aligned NCHW")
    return (activations * gradients.mean((-2, -1), keepdim=True)).sum(1).relu()


def graph(edges: Sequence[tuple[str, str]]) -> Any:
    """Build a Graphviz graph from directed edges. Rendering to a file also requires the Graphviz
    executable.

    Args:
        edges: Directed edges as pairs of source and destination names.

    Returns:
        A Graphviz Digraph containing the directed edges, ready to render.
    """
    result = optional("graphviz", "graph").Digraph()
    for start, end in edges:
        result.edge(start, end)
    return result
