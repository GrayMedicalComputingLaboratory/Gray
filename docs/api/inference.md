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

::: grayai.inference.tta
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import tta

volume = torch.randn(2, 1, 5, 32, 48)
image = volume[:, :, 2]
slices = volume[:, 0]

mask = tta(torch.sigmoid, image, mode="2d", space="probabilities")
center = tta(lambda x: x[:, 2:3], slices, mode="2.5d")
result = tta(torch.sigmoid, volume, mode="3d", space="probabilities")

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

::: grayai.inference.oof
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.inference import oof

folds = [0, 1, 0, 1]
targets = torch.tensor([1., 2., 3., 5.])

def fit_predict(train_idx, valid_idx):
    mean = targets[train_idx].mean()
    return mean.expand(len(valid_idx))

preds = oof(folds, fit_predict, summary=True)
assert preds.tolist() == [3.5, 2.0, 3.5, 2.0]
```

::: grayai.inference.oof_summary
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from grayai.inference import oof_summary

oof_summary([0, 1, 0, 2, 1, 0])
```
