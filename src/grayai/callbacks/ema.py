"""Exponential moving averages for PyTorch training loops."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn


class EMA:
    """Track an exponential moving average starting from the initial weights.

    Args:
        model: Training model on its final device. Use the unwrapped module for DDP.
        decay: Fraction of the previous average retained per update, in [0, 1).
            The current training weights contribute 1 - decay.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        if isinstance(decay, bool) or not 0 <= decay < 1:
            raise ValueError("decay must be in [0, 1)")
        self.model = model
        self.decay = float(decay)
        self.ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(self.decay))
        self.ema_model.requires_grad_(False).eval()
        # PyTorch copies the first sample. Seed it now so the first step averages.
        self.ema_model.update_parameters(model)

    def step(self) -> None:
        """Call once after each successful optimizer update.

        Returns:
            None. Updates the averaged parameters in place and copies current buffers,
            including BatchNorm running statistics and counters.
        """
        self.ema_model.update_parameters(self.model)

    def finalize(self) -> nn.Module:
        """Get the current EMA model for validation, inference or weight export.

        Returns:
            The live averaged module in evaluation mode with ordinary state_dict keys.
            Later step() calls update the same module. The training model is unchanged.
        """
        return self.ema_model.module.eval()

    def state_dict(self) -> dict[str, Any]:
        """Collect the EMA state for checkpointing.

        Returns:
            Decay, averaged weights, buffers and sample count including initialization.
            Save the training model and optimizer separately.
        """
        return {"decay": self.decay, "model": self.ema_model.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Resume averaging with the same model architecture and decay.

        Args:
            state: Data from state_dict() or the ema_model entry in a training checkpoint.

        Returns:
            None. Restores the averaged model without changing the training weights.
        """
        if state.get("decay") != self.decay:
            raise ValueError("EMA decay mismatch")
        self.ema_model.load_state_dict(state["model"])
