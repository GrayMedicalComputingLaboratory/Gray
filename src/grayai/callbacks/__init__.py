"""Independent callbacks with explicit inputs and no training runtime."""

from importlib.util import find_spec

from .checkpoint import ModelCheckpoint, OnExceptionCheckpoint
from .early_stopping import EarlyStopping
from .logging import (
    CSVLogger,
    ProgressBar,
    RichModelSummary,
    SwanLabLogger,
    TensorBoardLogger,
    WandBLogger,
)
from .scheduling import BatchSizeFinder, GradientAccumulationScheduler
from .timing import ProfilerCallback, Timer

# Keep logging usable in checkouts that omit other callback modules.
if find_spec(".averaging", __name__) is not None:
    from .averaging import ModelEMACallback, SWACallback
if find_spec(".manager", __name__) is not None:
    from .manager import Callback, CallbackManager
if find_spec(".monitors", __name__) is not None:
    from .monitors import DeviceStatsMonitor, GradientMonitor, LearningRateMonitor, TerminateOnNaN

__all__ = [
    "BatchSizeFinder",
    "CSVLogger",
    "Callback",
    "CallbackManager",
    "DeviceStatsMonitor",
    "EarlyStopping",
    "GradientAccumulationScheduler",
    "GradientMonitor",
    "LearningRateMonitor",
    "ModelCheckpoint",
    "ModelEMACallback",
    "OnExceptionCheckpoint",
    "ProfilerCallback",
    "ProgressBar",
    "RichModelSummary",
    "SWACallback",
    "SwanLabLogger",
    "TensorBoardLogger",
    "TerminateOnNaN",
    "Timer",
    "WandBLogger",
]
