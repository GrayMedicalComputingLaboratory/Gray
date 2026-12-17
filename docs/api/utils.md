# grayai.utils

::: grayai.utils.activate_env
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
# .env: PROJECT_NAME=grayai-demo
import os
from grayai.utils import activate_env

loaded = activate_env()
print(loaded, os.getenv("PROJECT_NAME"))
```

::: grayai.utils.snapshot
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from grayai.utils import snapshot

with TemporaryDirectory() as tmp:
    project = Path(tmp)
    (project / "config").mkdir()
    (project / "config/train.yaml").write_text("epochs: 20", encoding="utf-8")
    (project / "train.py").write_text("print('train')", encoding="utf-8")
    saved = snapshot(project, project / "outputs")
    assert (saved / "config/train.yaml").is_file()
    assert (saved / "train.py").is_file()
```

::: grayai.utils.log_config
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from grayai.utils import log_config

with TemporaryDirectory() as tmp:
    config = Path(tmp)
    (config / "model.json").write_text('{"depth": 50}', encoding="utf-8")
    (config / "train.yaml").write_text("train:\n  epochs: 20", encoding="utf-8")
    log_config(config)
    log_config(config / "train.yaml")

log_config({
    "data": {"batch_size": 128, "columns": {"fold": None}},
    "model": {"_target_": "timm.create_model", "pretrained": False},
    "fold": 1,
})
```

::: grayai.utils.parse_args
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import argparse
from grayai.utils import parse_args

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
args = parse_args(parser)
print(args.epochs)
assert parse_args(parser, ["--epochs", "5"]).epochs == 5
```

::: grayai.utils.load_weights
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.utils import load_weights

model = torch.nn.Linear(3, 2)
weights = torch.nn.Linear(3, 2).state_dict()
report = load_weights(model, {"state_dict": weights})
assert not any(report.values())
torch.testing.assert_close(model.weight, weights["weight"])
```

::: grayai.utils.resume_training
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from tempfile import TemporaryDirectory
import torch
from grayai.callbacks import SaveCheckpoint
from grayai.utils import resume_training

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

::: grayai.utils.get_environment_info
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from grayai.utils import get_environment_info

info = get_environment_info()
print(info["python"], info["torch"], info["gpus"])
```

::: grayai.utils.save_metadata
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import json
from tempfile import TemporaryDirectory
from grayai.utils import save_metadata

with TemporaryDirectory() as run:
    path = save_metadata(run)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    print(metadata["created_at"], metadata["environment"]["torch"])
```
