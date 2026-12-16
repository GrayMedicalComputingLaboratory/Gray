"""Headless-friendly views of supplied tensors and records."""

from .attribution import grad_cam, graph
from .plots import ErrorGallery, confusion_matrix, image_grid, overlay, training_curves

__all__ = [
    "ErrorGallery",
    "confusion_matrix",
    "grad_cam",
    "graph",
    "image_grid",
    "overlay",
    "training_curves",
]
