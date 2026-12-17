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

log_config({"optimizer": {"lr": 0.001, "amp": True}})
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
