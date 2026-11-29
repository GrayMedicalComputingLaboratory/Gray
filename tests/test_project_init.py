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

    with pytest.raises(ProjectExistsError):
        create_project(target)



def test_create_project_supports_segmentation_and_detection(tmp_path: Path):
    for task in ("segmentation", "detection"):
        target = create_project(tmp_path / task, task=task)
        config = (target / "source" / "config" / "base.yaml").read_text(encoding="utf-8")
        assert f"task: {task}" in config


def test_create_project_rejects_unknown_task(tmp_path: Path):
    with pytest.raises(ValueError):
        create_project(tmp_path / "unknown", task="unknown")
