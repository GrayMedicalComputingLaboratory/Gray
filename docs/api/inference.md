# grayai.inference

::: grayai.inference.ModelEnsemble
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import ModelEnsemble

models = [torch.nn.Linear(8, 2).eval() for _ in range(2)]
ensemble = ModelEnsemble(models, space="logits", weights=[2, 1])
scores = ensemble(torch.randn(4, 8))
print(scores.shape)  # torch.Size([4, 2])
```

::: grayai.inference.blend
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import blend

a = torch.tensor([0.8, 0.2])
b = torch.tensor([0.4, 0.6])
probs = blend([a, b], space="probabilities", weights=[3, 1])
torch.testing.assert_close(probs, torch.tensor([0.7, 0.3]))
```

::: grayai.inference.predict_batch
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import predict_batch

model = torch.nn.Linear(8, 3).eval()
batch = torch.randn(4, 8)
logits = predict_batch(model, batch)
print(logits.shape)  # torch.Size([4, 3])
```

::: grayai.inference.predict_batches
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import predict_batches

model = torch.nn.Linear(8, 3).eval()
batches = torch.randn(10, 8).split(4)
for scores in predict_batches(model, batches):
    print(scores.shape)  # [4, 3], [4, 3], [2, 3]
```

::: grayai.inference.TTA
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import TTA

volume = torch.randn(2, 1, 5, 32, 48)
image = volume[:, :, 2]
slices = volume[:, 0]

mask = TTA(torch.sigmoid, image, mode="2d", space="probabilities")
center = TTA(lambda x: x[:, 2:3], slices, mode="2.5d")
result = TTA(torch.sigmoid, volume, mode="3d", space="probabilities")

torch.testing.assert_close(mask, result[:, :, 2])
torch.testing.assert_close(center, image)
```

::: grayai.inference.vote
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import vote

labels = torch.tensor([[0, 1, 2], [0, 2, 2], [1, 1, 0]])
predictions = vote(labels)
print(predictions.tolist())  # [0, 1, 2]
```

::: grayai.inference.OOF
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from grayai.callbacks import SaveCheckpoint
from grayai.inference import OOF, predict_batch


def valid_one_epoch(model, x, y):
    preds = predict_batch(model.eval(), x)
    return -(preds - y).abs().mean().item()


x = torch.arange(4.0).reshape(-1, 1)
y = 2 * x
oof = OOF(summary=True)

with TemporaryDirectory() as tmp:
    for fold, ids in enumerate(([0, 2], [1, 3]), start=1):
        train_ids = [i for i in range(len(x)) if i not in ids]
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        directory = Path(tmp) / f"fold-{fold}"
        checkpoint = SaveCheckpoint(directory)

        for epoch in range(3):
            model.train()
            optimizer.zero_grad()
            loss = (model(x[train_ids]) - y[train_ids]).square().mean()
            loss.backward()
            optimizer.step()
            score = valid_one_epoch(model, x[ids], y[ids])
            checkpoint.save(model, epoch=epoch, score=score)

        model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
        preds = predict_batch(model.eval(), x[ids])
        oof.update(fold=fold, preds=preds, targets=y[ids], ids=ids)

    result = oof.compute()
    assert result.ids == [0, 2, 1, 3]
    assert result.folds.tolist() == [1, 1, 2, 2]
    oof.save(Path(tmp) / "oof.csv")
```
