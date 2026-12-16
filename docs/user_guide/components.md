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

## Keep the best checkpoint

The writer controls the file format. `step` calls `model.state_dict` only for qualifying scores. Use a dedicated directory because saving a better result removes the displaced file. This example discards the temporary directory on exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from grayai.callbacks import ModelCheckpoint

def write(path, state, *, step):
    torch.save({"step": step, "model": state}, path)

model = torch.nn.Linear(8, 2)
with TemporaryDirectory() as directory:
    keep = ModelCheckpoint(Path(directory), mode="min", k=1, writer=write)
    first = keep.step(0.42, 0, model.state_dict)
    best = keep.step(0.35, 1, model.state_dict)
    assert best.is_file() and not first.exists()
```

Use `OnExceptionCheckpoint(path, writer).capture(state, step=step)` as a context manager to attempt a save on failure. The original exception propagates. Inspect `save_error` for a writer failure.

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
