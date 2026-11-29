from pathlib import Path

import pytest

from gray.project_init import ProjectExistsError, create_project, normalize_package_name


def test_normalize_package_name():
    assert normalize_package_name("My Demo-2026") == "my_demo_2026"
    assert normalize_package_name("123-images") == "project_123_images"


def test_create_project_writes_rendered_template(tmp_path: Path):
    target = create_project(tmp_path / "demo-project")

    assert (target / "source" / "config" / "base.yaml").is_file()
    assert (target / "source" / "train.py").is_file()
    config_text = (target / "source" / "config" / "base.yaml").read_text()
    assert not (target / "configs").exists()
    assert "training:" in config_text
    assert "project: demo-project" in config_text
    assert "name: default" in config_text
    assert "run directory prefix" in config_text

    with pytest.raises(ProjectExistsError):
        create_project(target)



def test_create_project_supports_segmentation_and_detection(tmp_path: Path):
    for task in ("segmentation", "detection"):
        target = create_project(tmp_path / task, task=task)
        config = (target / "source" / "config" / "base.yaml").read_text(encoding="utf-8")
        assert f"task: {task}" in config
        expected_metric = {"segmentation": "Dice", "detection": "mAP"}[task]
        assert f"metric: [{expected_metric}]" in config


def test_create_project_rejects_unknown_task(tmp_path: Path):
    with pytest.raises(ValueError):
        create_project(tmp_path / "unknown", task="unknown")


def test_generated_project_includes_oof_swa_and_early_stop(tmp_path: Path):
    target = create_project(tmp_path / "cv-project")
    source = target / "source"

    assert (source / "validation" / "oof.py").is_file()
    assert not (source / "oof.py").exists()
    assert not (source / "swa.py").exists()
    assert not (source / "utils" / "early_stop.py").exists()
    assert (source / "utils" / "callback.py").is_file()
    callbacks = (source / "utils" / "callback.py").read_text(encoding="utf-8")
    assert "class EMA" in callbacks and "class SWA" in callbacks
    assert "def early_stop" in callbacks and "def save_checkpoint" in callbacks
    assert "early_stopping:" in (source / "config" / "base.yaml").read_text()
    config_text = (source / "config" / "base.yaml").read_text()
    assert "swa:" in config_text
    assert "auto_oof: false" in config_text
    assert "training.auto_oof" in (source / "train.py").read_text(encoding="utf-8")
    assert "metric: [Accuracy]" in config_text
    assert "folds: 5" in config_text
    assert "fold_csv_pattern: ../data/folds/folds.csv" in config_text
    assert "fold_column: fold" in config_text
    assert "splitter: groupkfold" in config_text
    folds_source = (source / "gen_folds.py").read_text(encoding="utf-8")
    assert "enumerate(splits, start=1)" in folds_source
    assert "one CSV with a 1-based validation-fold assignment" in folds_source
    assert "range(1, fold_count + 1)" in (source / "train.py").read_text(encoding="utf-8")
    assert "--devide" in (source / "train.py").read_text(encoding="utf-8")
    assert "create_run_dir(config)" in (source / "train.py").read_text(encoding="utf-8")
    assert "config.yaml" in (source / "utils" / "utils.py").read_text(encoding="utf-8")

    for module in source.rglob("*.py"):
        compile(module.read_text(encoding="utf-8"), str(module), "exec")


def test_early_stop_tracks_consecutive_non_improvements(tmp_path: Path):
    import importlib.util

    target = create_project(tmp_path / "early-stop-project")
    pytest.importorskip("torch")
    module_path = target / "source" / "utils" / "callback.py"
    spec = importlib.util.spec_from_file_location("project_early_stop", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    state = {}
    assert module.early_stop(0.8, state, patience=2) is False
    assert module.early_stop(0.81, state, patience=2) is False
    assert module.early_stop(0.80, state, patience=2) is False
    assert module.early_stop(0.79, state, patience=2) is True


def test_oof_scores_are_validated_and_saved(tmp_path: Path):
    import importlib.util

    import numpy as np

    target = create_project(tmp_path / "oof-project")
    module_path = target / "source" / "validation" / "oof.py"
    spec = importlib.util.spec_from_file_location("project_oof", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    labels = np.array([0, 1, 1])
    scores = np.array([0.1, 0.8, 0.7])
    assert module.validate_oof_scores(
        labels, scores, lambda truth, prediction: float(np.mean((prediction > 0.5) == truth))
    ) == 1.0
    saved = module.save_oof_scores(scores, tmp_path / "outputs" / "oof")
    np.testing.assert_array_equal(np.load(saved), scores)


def test_ema_tracks_model_updates(tmp_path: Path):
    import importlib.util

    torch = pytest.importorskip("torch")
    target = create_project(tmp_path / "ema-project")
    module_path = target / "source" / "utils" / "callback.py"
    spec = importlib.util.spec_from_file_location("project_ema_callback", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0)
    ema = module.EMA(model, decay=0.5)
    with torch.no_grad():
        model.weight.fill_(2)
    ema.update(model)
    torch.testing.assert_close(ema.model.weight, torch.tensor([[1.0]]))
    assert ema.updates == 1
