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

## Observe results

The profiler estimates FLOPs for supported operators. Inspect uncounted entries before comparing workloads. For CUDA benchmarks specify the device to synchronize. CPU memory reports process RSS in bytes. Pass prepared confusion matrices and error IDs to visualization functions and close returned figures. WandBLogger borrows an existing run. TensorBoardLogger closes only its own writer. Close progress and profiler callbacks in a finally block.

Registry discovery loads code only for explicitly allowed entry points. Register a constructor directly when no discovery is needed.
