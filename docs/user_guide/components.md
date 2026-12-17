# Component recipes

## Load local environment variables

Call `activate_env()` before initializing a logger or another service. It reads `.env` in the current working directory. Existing values take precedence. The log shows counts and the filename.

```python
from grayai.utils import activate_env

loaded = activate_env()
```

To replace only the project name, use `activate_env(keys=["PROJECT_NAME"], override=True)`. Changes apply to the current process and its future children. Shell commands and variable references stay literal.

## Reproducible batch order

Use the CPU generator returned by `seed_everything` for shuffling. `seed_worker` seeds Python and optional NumPy in each worker from its PyTorch seed.

```python
import torch
from torch.utils.data import DataLoader
from grayai.callbacks import seed_everything, seed_worker

loader = DataLoader(
    torch.arange(16), batch_size=4, shuffle=True, num_workers=2,
    generator=seed_everything(42), worker_init_fn=seed_worker,
)
```

## Early stopping

Allow one validation check without improvement and stop on the second miss.

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(mode="min", patience=1)
assert [stop.step(x) for x in (0.4, 0.5, 0.6)] == [False, False, True]
```

## Track EMA after optimizer updates

Create `ema = EMA(model, decay=0.999)` before training. Call `ema.step()` once after each successful `optimizer.step()`. Skip it during gradient accumulation and when mixed precision skips an update. Each step retains 99.9% of the previous average and adds 0.1% of the new weights. BatchNorm buffers are copied directly. EMA leaves the learning rate unchanged.

Use `ema.finalize()` for validation or pass it to the saver for a weights-only export. For resumable training, pass the base model and `ema_model=ema` to `SaveCheckpoint.save` with `format="ckpt"`. Restore the model and optimizer separately, then call `ema.load_state_dict(state["ema_model"])` with the same decay. You can also include `swa_model=swa` in the same checkpoint.

## Save weights and resume SWA

Call `save()` once after validation. The default `strategy="best_last"` writes the best and latest files. Choose `strategy="all"` to keep each epoch as well, for example to average weights offline. Use a dedicated directory. Switching strategies leaves existing files intact.

Use `format="pt"` for a model state dict or `"torchscript"` to export a scriptable model for inference. For training, use `"ckpt"` and pass the objects to preserve. In distributed training, save the unwrapped model on the main process only.

Call `swa.step(epoch)` after the final optimizer update of each epoch. From epoch 1 it returns True and SWALR takes over. Pass `swa_model=swa` to save the complete callback state. This example selects the best checkpoint using the base model’s validation loss. Use persistent storage for real runs. For BatchNorm, call `swa.finalize(train_loader)` after training to refresh statistics.

```python
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from grayai.callbacks import SWA, SaveCheckpoint

model = torch.nn.Linear(8, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
swa = SWA(model, optimizer, start_epoch=1, swa_lr=0.01)

with TemporaryDirectory() as folder:
    saver = SaveCheckpoint(folder, strategy="best_last", format="ckpt", mode="min")
    for epoch in range(3):
        optimizer.zero_grad()
        loss = model(torch.ones(4, 8)).square().mean()
        loss.backward()
        optimizer.step()
        if not swa.step(epoch):
            scheduler.step()
        with torch.no_grad():
            score = model(torch.zeros(2, 8)).square().mean().item()
        saver.save(
            model, epoch=epoch, score=score,
            optimizer=optimizer, scheduler=scheduler, swa_model=swa,
        )

    state = torch.load(Path(folder) / "last.ckpt", weights_only=True)
    model.load_state_dict(state["model"])
    scheduler.load_state_dict(state["scheduler"])
    swa.load_state_dict(state["swa_model"])
    optimizer.load_state_dict(state["optimizer"])
    saver.load_state_dict(state)
    next_epoch = state["epoch"] + 1
    assert swa.swa_model.n_averaged.item() == 2
    swa_model = swa.finalize()
```

## Slice stacks and volumes

The 2.5D mode preserves slice order while the predictor selects the center slice. The 3D mode transforms the volume and maps predictions back to the original grid.

```python
import torch
from grayai.inference import tta

volume = torch.randn(2, 1, 5, 32, 48)
slices = volume[:, 0]
center = tta(lambda x: x[:, 2:3], slices, mode="2.5d")
torch.testing.assert_close(center, volume[:, :, 2])

mask = tta(torch.sigmoid, volume, mode="3d", space="probabilities")
torch.testing.assert_close(mask, volume.sigmoid())
```
