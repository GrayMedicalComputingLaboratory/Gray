# GrayAI

Independent Components, Unified Ecosystem.

GrayAI provides modular PyTorch engineering utilities. The new package is in
[`src/grayai`](src/grayai). See the [installation guide](docs/getting_started/install.md),
[component recipes](docs/user_guide/components.md), [bilingual API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) and [中文说明](README.zh-CN.md).

```bash
uv pip install .
```

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(patience=1)
assert [stop.step(x) for x in (0.5, 0.6, 0.7)] == [False, False, True]
```

<details>
<summary>Legacy Gray CV Framework v0.5.1 documentation</summary>

<p align="center">
  <img src="https://raw.githubusercontent.com/GrayMedicalComputingLaboratory/Gray/main/docs/assets/gray.png" alt="Gray Medical Computing Laboratory" width="360">
</p>

# Gray CV Framework

Gray is a reusable computer-vision framework and project scaffold. It provides configuration loading, reproducibility helpers, image/DICOM utilities, logging, inference helpers, and a project-owned workflow dispatcher. Dataset schemas, models, losses, metrics, transforms, and task-specific training behavior stay in the project.

## Install

```bash
python -m pip install --upgrade "gray @ git+ssh://git@github.com/GrayMedicalComputingLaboratory/Gray.git@v0.5.1"
```

Optional dependencies:

```bash
python -m pip install "gray[server]"  # TorchScript server inference
python -m pip install "gray[nnunet]"  # nnU-Net integration
```

## Initialize a project

```bash
gray init gray_cv_project --task classification
```

Supported tasks are `classification`, `segmentation`, and `detection`. The command creates a project directory whose code and config live directly under `source/`. It refuses to overwrite an existing path. The generated starter leaves dataset/model-specific functions for the project author to implement. The scaffold includes optional early stopping, checkpoint saving, PyTorch SWA and EMA averaging in `source/utils/callback.py`, and OOF validation/export in `source/validation/oof.py`. Metric selection is configured by one or more case-insensitive names in `source/config/base.yaml`; SWA and EMA cannot be enabled together.

```text
gray_cv_project/
└── source/
    ├── config/
    ├── data/
    ├── engine/
    ├── loss/
    ├── metric/
    ├── model/
    ├── transform/
    ├── validation/
    ├── utils/
    ├── gen_folds.py
    ├── local_infer.py
    ├── server_infer.py
    └── train.py
```

Set `data.csv`, `data.id_column`, `data.folds`, and `data.splitter` in `source/config/base.yaml`, then create one fold-assignment CSV with `python gen_folds.py --config config/base.yaml`. Each sample row receives a 1-based `fold` value. Choose `groupkfold` or `sgkf` (which also requires `data.stratify_column`). Train every fold with `python train.py --config config/base.yaml`, or one fold/GPU with `--fold 1 --device 0` (`--devide` is also accepted).

Install the generated project's dependencies and start training from `source/`:

```bash
python -m pip install -r source/requirements.txt
cd source
python train.py --config config/base.yaml
```

## Workflow CLI

Projects can also expose `train`, `validate`, `analyze`, `predict`, or `local_infer` functions using `package.module:function` entrypoints in a self-contained YAML. Gray passes the resolved config dictionary to that function and writes dictionary results to the stage output directory.

```bash
gray train --config configs/base.yaml
gray validate --config configs/base.yaml
```

The config filename determines `experiment_id`. Relative paths resolve from the config file's directory. Hydra `defaults` and config groups are not supported. `gray.experiment.artifact_dir(config, stage)` provides a deterministic local output path.

## Inference

The generated project's `source/local_infer.py` can import and call its own model, transforms, and project functions. The generated `source/server_infer.py` is a standalone TorchScript image entrypoint and does not select a task.

Gray also provides `gray server_infer` for an exported TorchScript image model plus a `gray.server.v1` manifest:

```bash
gray server_infer --model model.pt --manifest manifest.json --input image.png
```

## Core utilities

- `gray.runtime`: device validation and deterministic seeding.
- `gray.inference`: test-time augmentation and classification ensemble helpers.
- `gray.dicom`: stateless DICOM pixel and volume operations; Series selection remains project-owned.
- `gray.utils.logging`: Rich console/file logging with optional tracker-compatible callbacks.
- `gray.nnunet`: nnU-Net v2 runner and path helpers.

## Development

```bash
uv run pytest -q tests
uv build
```

See [Architecture](docs/ARCHITECTURE.md), [Extending Gray](docs/EXTENDING.md), [Commercial Baseline](docs/COMMERCIAL_BASELINE.md), and the [API Reference](https://graymedicalcomputinglaboratory.github.io/Gray/api.html). The API Reference documents public inputs, outputs, errors, and runnable call patterns; project-generated training APIs are documented in each generated project's `source/README.md`.

</details>
