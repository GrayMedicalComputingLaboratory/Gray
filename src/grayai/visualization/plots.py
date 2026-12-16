"""GrayAI visualization plots utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch import Tensor

from grayai.utils import optional


def _array(x: Tensor) -> Any:
    return x.detach().float().cpu().numpy()


def _plot() -> Any:
    return optional("matplotlib.pyplot", "visualization")


def image_grid(
    images: Sequence[Tensor],
    *,
    titles: Sequence[str] | None = None,
    columns: int = 4,
    cmap: str = "viridis",
) -> Any:
    """Render HW or HWC images, feature planes, attention or error cases."""
    if len(images) == 0 or columns < 1 or titles is not None and len(titles) != len(images):
        raise ValueError("invalid image grid")
    cols = min(columns, len(images))
    fig, axes = _plot().subplots((len(images) + cols - 1) // cols, cols, squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(images):
            ax.imshow(_array(images[i]), cmap=cmap)
            if titles is not None:
                ax.set_title(titles[i])
    return fig


def confusion_matrix(matrix: Tensor, labels: Sequence[str]) -> Any:
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError("label mismatch")
    fig, ax = _plot().subplots()
    ax.imshow(_array(matrix))
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
    )
    return fig


def training_curves(history: Mapping[str, Sequence[float]]) -> Any:
    fig, ax = _plot().subplots()
    for name, series in history.items():
        ax.plot(series, label=name)
    ax.legend()
    return fig


def overlay(
    image: Tensor, *, mask: Tensor | None = None, boxes: Tensor | None = None, alpha: float = 0.4
) -> Any:
    """Display aligned HW masks and pixel xyxy boxes on an HW or HWC image."""
    if mask is not None and mask.shape != image.shape[:2]:
        raise ValueError("mask shape mismatch")
    if boxes is not None and (boxes.ndim != 2 or boxes.size(-1) != 4):
        raise ValueError("expected xyxy")
    fig = image_grid([image], cmap="gray")
    ax = fig.axes[0]
    if mask is not None:
        ax.imshow(_array(mask), alpha=alpha, cmap="tab20")
    if boxes is not None:
        for x, y, x2, y2 in _array(boxes):
            ax.add_patch(_plot().Rectangle((x, y), x2 - x, y2 - y, fill=False, color="red"))
    return fig


class ErrorGallery:
    """Render a caller-selected subset of images in the supplied ID order."""

    def __init__(self, images: Mapping[str, Tensor], captions: Mapping[str, str]):
        self.images, self.captions = images, captions

    def render(self, ids: Sequence[str], *, columns: int = 4) -> Any:
        return image_grid(
            [self.images[k] for k in ids], titles=[self.captions[k] for k in ids], columns=columns
        )
