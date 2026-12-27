"""Epoch-based stochastic weight averaging for PyTorch training loops."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch import nn
    from torch.optim.swa_utils import AveragedModel


def _averaged_model(model: nn.Module) -> AveragedModel:
    from torch.optim.swa_utils import AveragedModel

    return AveragedModel(model)


class SWA:
    """Average training weights once per epoch starting at start_epoch.

    Args:
        model: Training model on its final device. Use the unwrapped module for DDP.
        optimizer: Optimizer used by the training loop.
        start_epoch: First epoch to include, using the same numbering as step().
        swa_lr: Target learning rate for PyTorch SWALR.
        anneal_epochs: Number of epochs for cosine annealing to swa_lr.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        start_epoch: int,
        swa_lr: float,
        anneal_epochs: int = 10,
    ) -> None:
        from torch.optim.swa_utils import SWALR

        for name, value in (("start_epoch", start_epoch), ("anneal_epochs", anneal_epochs)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if isinstance(swa_lr, bool) or not math.isfinite(swa_lr) or swa_lr <= 0:
            raise ValueError("swa_lr must be positive and finite")
        self.model = model
        self.optimizer = optimizer
        self.start_epoch = start_epoch
        self.swa_lr = float(swa_lr)
        self.anneal_epochs = anneal_epochs
        self.last_epoch = -1
        self.swa_model: AveragedModel | None = None
        # Register SWALR before the first optimizer step. With one annealing step
        # the initial LR stays unchanged and the first active epoch sets swa_lr.
        self.scheduler = SWALR(optimizer, swa_lr=self.swa_lr, anneal_epochs=max(1, anneal_epochs))

    def step(self, epoch: int) -> bool:
        """Call after the final optimizer update of the epoch.

        Args:
            epoch: Nonnegative epoch index, strictly increasing across calls.

        Returns:
            True when weights and SWALR were updated. False before start_epoch,
            when the caller can still step the original epoch scheduler.
        """
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= self.last_epoch:
            raise ValueError("epoch must be a nonnegative, strictly increasing integer")
        if epoch >= self.start_epoch:
            if self.swa_model is None:
                self.swa_model = _averaged_model(self.model)
            self.swa_model.update_parameters(self.model)
            self.scheduler.step()
        self.last_epoch = epoch
        return epoch >= self.start_epoch

    def finalize(
        self, train_loader: Iterable[Any] | None = None, *, device: str | torch.device | None = None
    ) -> nn.Module:
        """Prepare the averaged model for inference without modifying the training model.

        Args:
            train_loader: Training batches for refreshing BatchNorm statistics.
                Required for tracked BatchNorm. Tuple or list batches use the first item.
            device: Device for calibration inputs. Defaults to the averaged model's device.

        Returns:
            The underlying averaged module in evaluation mode, with ordinary state_dict keys.
        """
        import torch
        from torch import nn
        from torch.optim.swa_utils import update_bn

        if self.swa_model is None:
            raise RuntimeError("SWA has not started yet")
        averaged = self.swa_model.module
        if any(
            isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats
            for m in averaged.modules()
        ):
            if train_loader is None:
                raise ValueError("train_loader is required to refresh BatchNorm statistics")
            target = (
                torch.device(device) if device is not None else self.swa_model.n_averaged.device
            )
            update_bn(train_loader, averaged, device=target)
        return averaged.eval()

    def state_dict(self) -> dict[str, Any]:
        """Collect callback state for resuming training.

        Returns:
            Configuration, last epoch, averaged weights with update count and SWALR state.
            Save the training model and optimizer separately.
        """
        return {
            "start_epoch": self.start_epoch,
            "swa_lr": self.swa_lr,
            "anneal_epochs": self.anneal_epochs,
            "last_epoch": self.last_epoch,
            "model": self.swa_model.state_dict() if self.swa_model is not None else None,
            "scheduler": self.scheduler.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Resume SWA with a matching training model and optimizer.

        Args:
            state: Data from state_dict() with the same SWA configuration.

        Returns:
            None. Restores the epoch, averaging history and scheduler. Load the
            optimizer state after this call to restore the saved learning rates.
        """
        if any(
            state.get(k) != getattr(self, k) for k in ("start_epoch", "swa_lr", "anneal_epochs")
        ):
            raise ValueError("SWA configuration mismatch")
        epoch = state["last_epoch"]
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < -1:
            raise ValueError("invalid last_epoch")
        active = epoch >= self.start_epoch
        if (state["model"] is not None) != active or not isinstance(state["scheduler"], dict):
            raise ValueError("inconsistent SWA state")
        if active:
            self.swa_model = _averaged_model(self.model)
            self.swa_model.load_state_dict(state["model"])
        else:
            self.swa_model = None
        self.scheduler.load_state_dict(state["scheduler"])
        self.last_epoch = epoch
