# Component recipes

## Decide when to stop

Call a component directly or connect its step method to a named event. Emit events from your own code. Higher priority runs first, with insertion order breaking ties. Callback state is keyed by registration name.

```python
from grayai.callbacks import CallbackManager, EarlyStopping

manager = CallbackManager()
manager.add("stop", EarlyStopping(patience=0), event="on_validation_end")
manager.emit("on_validation_end", value=0.25)
saved = manager.state_dict()
assert manager.emit("on_validation_end", value=0.30)["stop"]
manager.load_state_dict(saved)
```

## Work with external state

Pass named tensors to ModelEMA or SWA after successful optimizer updates. Integer buffers are copied. The application owns the original tensors. Call clip_grad_norm only once per update after accumulation. If AMP already unscaled gradients, leave scale at one. Use equal-size microbatches with accumulation_step.

```python
import torch
from grayai.optim import ModelEMA

ema = ModelEMA(decay=0.5)
ema.update({"w": torch.tensor(2.)})
ema.update({"w": torch.tensor(4.)})
assert ema.values["w"].item() == 3.
```

Save only trusted tensor and plain data mappings with save_checkpoint. Use a dedicated directory for ModelCheckpoint.

## Align data and predictions

Use IndexedDataset to preserve IDs. Split groups before sampling. BalancedSampler draws with replacement. OOFCollector tracks one repeat at a time. Use disjoint calibration data and supply a scoring callable to find_threshold. A score tie chooses the smallest threshold.

Set external modules to evaluation mode before calling predict_batch. For segmentation, spatial_tta restores the original grid before averaging. ModelEnsemble assumes identical sample and class order. Use ensemble on saved records for ID alignment. Predictions carry their score space and optional class order.

## Choose a TTA mode

Pass a prediction function and a batch. For segmentation, each prediction is mapped back to the original orientation before averaging. For classification, set `classification=True` to average scores directly.

| Mode | Input | Views |
| --- | --- | --- |
| `2d` (default) | `[B, C, H, W]` | Original, width flip and a 90° turn in the H–W plane |
| `2.5d` | `[B, K, H, W]` or `[B, C, K, H, W]` | Same three views for all K adjacent slices, in order. The predictor can return a center-slice mask. |
| `3d` | `[B, C, D, H, W]` | Five views including separate height and depth flips. Spatial predictions must retain the input D, H and W. |

Supply a preassembled slice stack for 2.5D. Replace the sample functions below with your own predictors.

```python
import torch
from grayai.inference import spatial_tta

volume = torch.randn(2, 1, 3, 32, 48)
image = volume[:, :, 1]
stack = volume[:, 0]
mask_2d = spatial_tta(torch.sigmoid, image, mode="2d", space="probabilities")
mask_25d = spatial_tta(lambda x: x.mean(1, keepdim=True), stack, mode="2.5d")
mask_3d = spatial_tta(torch.sigmoid, volume, mode="3d", space="probabilities")
```

## Display training progress

Install the `progress` extra. This example uses sample batch values. In a training loop, pass your data loader to `wrap()` and the computed metrics to `record()`. Epoch indices start at zero.

```python
from grayai.callbacks import ProgressBar

bar = ProgressBar(objective="loss", monitor="val/dice")
with bar.display(fold=1):
    bar.begin_epoch(epoch=0, total=5, lr=0.001)
    losses = list(bar.wrap([0.3, 0.1], 2, "train"))
    bar.record("train", {"loss": sum(losses) / len(losses)})
    scores = list(bar.wrap([0.85, 0.90], 2, "val"))
    bar.record("val", {"dice": sum(scores) / len(scores)})
    bar.end_epoch(seconds=2.3, best=True)
```

The live bar clears after each stage. The epoch summary highlights loss in red and the monitored score in green. With `live=False`, only summaries remain. The `display()` context closes the bar automatically.

## Track experiments with SwanLab

Run `uv pip install ".[swanlab]"` from the source directory. The logger saves runs offline by default. Training and validation can share a step. Both metrics are saved and `epoch` is written once.

```python
from contextlib import closing
from grayai.callbacks import SwanLabLogger

with closing(SwanLabLogger(project="GrayAI", name="fold1")) as logger:
    logger.log(10, {"epoch": 1, "train/loss": 0.21})
    logger.log(10, {"epoch": 1, "val/dice": 0.91})
```

For cloud sync, sign in to SwanLab and pass `mode="online"`. To use an existing run, pass `SwanLabLogger(run=run)` and finish the run yourself.

## Observe results

The profiler estimates FLOPs for supported operators. Inspect uncounted entries before comparing workloads. For CUDA benchmarks specify the device to synchronize. CPU memory reports process RSS in bytes. Pass prepared confusion matrices and error IDs to visualization functions and close returned figures. WandBLogger borrows an existing run. TensorBoardLogger closes only its own writer. Close progress and profiler callbacks in a finally block.

Registry discovery loads code only for explicitly allowed entry points. Register a constructor directly when no discovery is needed.
