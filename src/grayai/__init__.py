"""GrayAI independent PyTorch utilities."""

from importlib.metadata import version
from typing import TYPE_CHECKING

__version__ = version("grayai")

if TYPE_CHECKING:
    from .callbacks import seed_everything as seed_everything


def __getattr__(name: str):
    """Keep torch unloaded until the seeding helper is requested."""
    if name == "seed_everything":
        from .callbacks import seed_everything

        return seed_everything
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
