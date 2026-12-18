"""Argument parsing for scripts and interactive kernels."""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence


def resolve_jupyter_args(parser: ArgumentParser, args: Sequence[str] | None = None) -> Namespace:
    """Parse script arguments or use parser defaults in an IPython kernel.

    Args:
        parser: Configured argparse.ArgumentParser. Required arguments still apply.
        args: Explicit argument tokens without the program name. By default, use an
            empty list in a running notebook kernel and sys.argv[1:] in a script.

    Returns:
        The parsed argparse.Namespace. Invalid or missing arguments follow the
        parser's normal error handling. The process argument list is unchanged.
    """
    if args is None:
        get_shell = getattr(sys.modules.get("IPython"), "get_ipython", None)
        if get_shell is not None and getattr(get_shell(), "kernel", None) is not None:
            args = []
    return parser.parse_args(args)
