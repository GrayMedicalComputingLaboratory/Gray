# grayai.evaluation

::: grayai.evaluation.OOF
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from grayai.checkpoint import SaveCheckpoint
from grayai.evaluation import OOF
from grayai.inference import predict_batch


def valid_one_epoch(model, x, y):
    preds = predict_batch(model.eval(), x)
    error = preds - y
    score = -error.abs().mean().item()
    loss = error.square().mean().item()
    return score, loss, preds, y


x = torch.arange(4.0).reshape(-1, 1)
y = 2 * x

with TemporaryDirectory() as tmp:
    oof = OOF(output_dir=tmp, summary=True)
    for fold, ids in enumerate(([0, 2], [1, 3]), start=1):
        train_ids = [i for i in range(len(x)) if i not in ids]
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        directory = Path(tmp) / f"fold-{fold}"
        checkpoint = SaveCheckpoint(directory)

        for epoch in range(1, 4):
            model.train()
            optimizer.zero_grad()
            loss = (model(x[train_ids]) - y[train_ids]).square().mean()
            loss.backward()
            optimizer.step()
            score, _, _, _ = valid_one_epoch(model, x[ids], y[ids])
            checkpoint.save(model, epoch=epoch, score=score)

        model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
        score, loss, logits, targets = valid_one_epoch(model, x[ids], y[ids])
        result = oof(fold, logits, targets, score=score, loss=loss, ids=ids)

    assert result.ids == [0, 2, 1, 3]
    assert result.folds.tolist() == [1, 1, 2, 2]
    assert (Path(tmp) / "oof.csv").is_file()
    assert (Path(tmp) / "oof_summary.csv").is_file()
```
