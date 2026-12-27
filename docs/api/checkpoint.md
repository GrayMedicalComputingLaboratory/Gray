# grayai.checkpoint

::: grayai.checkpoint.SaveCheckpoint
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from tempfile import TemporaryDirectory
import torch
from grayai.checkpoint import SaveCheckpoint, load_weights

model = torch.nn.Linear(8, 2)
with TemporaryDirectory() as folder:
    saver = SaveCheckpoint(folder, save_strategy="best_last", format="pkl")
    saver.save(model, epoch=1, score=0.31)
    paths = saver.save(model, epoch=2, score=0.42)
    print(saver.best_epoch, paths["last"].name)  # 2 last.pkl
    load_weights(model, paths["best"])
```

::: grayai.checkpoint.load_weights
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.checkpoint import load_weights

model = torch.nn.Linear(3, 2)
weights = torch.nn.Linear(3, 2).state_dict()
report = load_weights(model, {"state_dict": weights})
assert not any(report.values())
torch.testing.assert_close(model.weight, weights["weight"])
```

::: grayai.checkpoint.resume_training
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from tempfile import TemporaryDirectory
import torch
from grayai.checkpoint import SaveCheckpoint, resume_training

with TemporaryDirectory() as run:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    saver = SaveCheckpoint(run, format="ckpt")
    paths = saver.save(model, epoch=4, score=0.8, optimizer=optimizer)

    restored = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(restored.parameters())
    saver = SaveCheckpoint(run, format="ckpt")
    start = resume_training(restored, paths["last"], optimizer=opt, checkpoint=saver)
    assert start == 5 and saver.best_score == 0.8
```
