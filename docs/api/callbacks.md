# grayai.callbacks

::: grayai.callbacks.EMA
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.callbacks import EMA

model = torch.nn.Linear(8, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
ema = EMA(model, decay=0.999)

for _ in range(3):
    optimizer.zero_grad()
    loss = model(torch.ones(4, 8)).square().mean()
    loss.backward()
    optimizer.step()
    ema.step()

ema_model = ema.finalize()
with torch.inference_mode():
    predictions = ema_model(torch.ones(4, 8))
assert predictions.shape == (4, 2)
```

::: grayai.callbacks.SWA
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.callbacks import SWA

model = torch.nn.Linear(8, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
swa = SWA(model, optimizer, start_epoch=2, swa_lr=0.01)

for epoch in range(1, 5):
    optimizer.zero_grad()
    loss = model(torch.ones(4, 8)).square().mean()
    loss.backward()
    optimizer.step()
    swa.step(epoch)

swa_model = swa.finalize()
assert not swa_model.training
```

::: grayai.callbacks.CSVLogger
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from grayai.callbacks import CSVLogger

path = Path("runs/demo/metrics.csv")
logger = CSVLogger(path)
logger.log(step=1, values={"loss": 0.42, "accuracy": 0.81})
logger.log(step=2, values={"loss": 0.31, "accuracy": 0.87})
print(path.read_text(encoding="utf-8"))
```

::: grayai.callbacks.EarlyStopping
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(mode="min", patience=1)
for epoch, loss in enumerate([0.40, 0.32, 0.35, 0.37], start=1):
    if stop.step(loss):
        print(epoch)  # 4
        break
```

::: grayai.callbacks.load_config
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from grayai.callbacks import load_config

with TemporaryDirectory() as tmp:
    config = Path(tmp)
    (config / "model.json").write_text('{"depth": 50}', encoding="utf-8")
    (config / "train.yaml").write_text("train:\n  epochs: 20", encoding="utf-8")
    load_config(config)
    load_config(config / "train.yaml")

load_config({
    "data": {"batch_size": 128, "columns": {"fold": None}},
    "model": {"_target_": "timm.create_model", "pretrained": False},
    "fold": 1,
})
```

::: grayai.callbacks.ProgressBar
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from time import perf_counter
from grayai.callback import progress_bar

losses = [0.6, 0.4, 0.2]
with progress_bar().display() as bar:
    start = perf_counter()
    bar.begin_epoch(epoch=0, total=1, lr=0.001)
    total = sum(bar.wrap(losses, total=len(losses), label="train"))
    bar.record("train", {"loss": total / len(losses)})
    bar.end_epoch(seconds=perf_counter() - start)
```

::: grayai.callbacks.RichModelSummary
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from torch import nn
from grayai.callbacks import RichModelSummary

model = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
RichModelSummary(max_depth=1).show(model)  # 36 + 10 = 46
```

::: grayai.callbacks.SaveCheckpoint
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from tempfile import TemporaryDirectory
import torch
from grayai.callbacks import SaveCheckpoint
from grayai.utils import load_weights

model = torch.nn.Linear(8, 2)
with TemporaryDirectory() as folder:
    saver = SaveCheckpoint(folder, save_strategy="best_last", format="pkl")
    saver.save(model, epoch=1, score=0.31)
    paths = saver.save(model, epoch=2, score=0.42)
    print(saver.best_epoch, paths["last"].name)  # 2 last.pkl
    load_weights(model, paths["best"])
```

::: grayai.callbacks.SwanLabLogger
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
# pip install "grayai[swanlab]"
from grayai.callbacks import SwanLabLogger

logger = SwanLabLogger(project="grayai-demo", mode="offline")
try:
    logger.log(1, {"epoch": 1, "train/loss": 0.32})
    logger.log(1, {"epoch": 1, "val/loss": 0.36})
finally:
    logger.close()
```

::: grayai.callbacks.TensorBoardLogger
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
# pip install "grayai[tensorboard]"
from grayai.callbacks import TensorBoardLogger

logger = TensorBoardLogger(directory="runs/demo")
try:
    for step, loss in enumerate([0.42, 0.31, 0.25]):
        logger.log(step, {"train/loss": loss})
finally:
    logger.close()

# tensorboard --logdir runs/demo
```

::: grayai.callbacks.Timer
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from grayai.callbacks import Timer

timer = Timer()
timer.start()
total = sum(range(100_000))
seconds = timer.stop()
print(f"{total} in {seconds * 1000:.2f} ms")
```

::: grayai.callbacks.seed_everything
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.callbacks import seed_everything

rng = seed_everything(42)
order = torch.randperm(8, generator=rng)
again = torch.randperm(8, generator=seed_everything(42))
assert torch.equal(order, again)
print(order.tolist())
```

::: grayai.callbacks.seed_worker
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from torch.utils.data import DataLoader
from grayai.callbacks import seed_everything, seed_worker

if __name__ == "__main__":
    loader = DataLoader(
        range(12), batch_size=4, shuffle=True, num_workers=2,
        generator=seed_everything(42), worker_init_fn=seed_worker,
    )
    for batch in loader:
        print(batch.tolist())
```

::: grayai.callbacks.WandBLogger
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
# pip install "grayai[wandb]"
import wandb
from grayai.callbacks import WandBLogger

with wandb.init(project="grayai-demo", mode="offline") as run:
    logger = WandBLogger(run)
    logger.log(step=1, values={"train/loss": 0.32})
```
