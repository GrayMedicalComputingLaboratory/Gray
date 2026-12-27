"""Model parameter summaries."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from ._report import _log_report


class RichModelSummary:
    """Show per-module parameter counts and a deduplicated model total.

    Args:
        max_depth: Number of module levels to display. Use 1 for direct children, 0 for the total
            alone, or a negative value for all levels.
        console: Rich Console for the table. Omit to use the default Rich console.
    """

    def __init__(self, max_depth: int = 1, *, console: Any = None):
        self.max_depth = max_depth
        self.console = console

    def show(self, model: torch.nn.Module) -> None:
        """Include frozen parameters and count shared weights once in the total.

        Args:
            model: PyTorch model to inspect. Each row includes the module’s descendants. No
                forward pass is needed.

        Returns:
            None. Prints a layer table and the total parameter count, mirroring it to the
            configured job log.
        """
        console = self.console if self.console is not None else import_module("rich").get_console()
        table = import_module("rich.table").Table(
            title="🧠 Model Summary", header_style="bold bright_cyan"
        )
        text = import_module("rich.text").Text
        table.add_column("Layer")
        table.add_column("Type")
        table.add_column("Parameters", justify="right", no_wrap=True)

        def count(module: torch.nn.Module) -> str:
            return f"{sum(p.numel() for p in module.parameters()):,}"

        for name, module in model.named_modules():
            if name and (self.max_depth < 0 or name.count(".") < self.max_depth):
                table.add_row(text(name), text(type(module).__name__), count(module))
        table.add_section()
        table.add_row("Total", "", count(model), style="bold bright_yellow")
        console.print(table)
        _log_report(console, table)
