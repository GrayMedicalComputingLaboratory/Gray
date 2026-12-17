"""Whole-slide image utilities."""

from .heatmap import generate_heatmap
from .patch import extract_patches, patch_coordinates
from .slide import get_mpp, get_thumbnail

__all__ = ["extract_patches", "generate_heatmap", "get_mpp", "get_thumbnail", "patch_coordinates"]
