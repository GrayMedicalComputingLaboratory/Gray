# grayai.utils

::: grayai.utils.seed_everything
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import torch
from grayai.utils import seed_everything

rng = seed_everything(42)
order = torch.randperm(8, generator=rng)
again = torch.randperm(8, generator=seed_everything(42))
assert torch.equal(order, again)
print(order.tolist())
```

::: grayai.utils.seed_worker
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from torch.utils.data import DataLoader
from grayai.utils import seed_everything, seed_worker

if __name__ == "__main__":
    loader = DataLoader(
        range(12), batch_size=4, shuffle=True, num_workers=2,
        generator=seed_everything(42), worker_init_fn=seed_worker,
    )
    for batch in loader:
        print(batch.tolist())
```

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

::: grayai.utils.resolve_jupyter_args
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import argparse
from grayai.utils import resolve_jupyter_args

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
args = resolve_jupyter_args(parser)
print(args.epochs)
assert resolve_jupyter_args(parser, ["--epochs", "5"]).epochs == 5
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
