import ast
import importlib
import subprocess
import sys
from pathlib import Path

import grayai


def test_imports():
    allowed = {
        "utils": "",
        "callbacks": "_monitor",
        "checkpoint": "_monitor",
        "inference": "",
        "evaluation": "",
        "dicom": "",
        "wsi": "",
    }
    root = Path(grayai.__file__).parent
    assert {p.name for p in root.iterdir() if (p / "__init__.py").exists()} == set(allowed)
    for name, deps in allowed.items():
        domain = importlib.import_module("grayai." + name)
        assert all(hasattr(domain, key) for key in domain.__all__)
        for path in (root / name).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    assert node.level <= 1
                    assert all(alias.name != "*" for alias in node.names)
                    assert node.module != "grayai"
                    if node.module and node.module.startswith("grayai."):
                        assert node.module.split(".")[1] in deps.split()
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("grayai."):
                            assert alias.name.split(".")[1] in deps.split()


def test_lightweight_imports():
    code = """
import sys
import grayai
import grayai.dicom
import grayai.wsi
from grayai.utils import resolve_jupyter_args
from grayai.callbacks import Timer, EarlyStopping, ProgressBar
from grayai.checkpoint import SaveCheckpoint

assert not EarlyStopping().step(0.5)
assert SaveCheckpoint(".").best_score is None
heavy = {"torch", "dotenv", "rich", "yaml", "pydicom", "SimpleITK", "openslide", "cv2", "matplotlib"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
import grayai.inference
assert not {"swanlab", "wandb", "tensorboard"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_public_apis_belong_to_their_domain():
    root = Path(grayai.__file__).parent
    for init in root.glob("*/__init__.py"):
        domain = importlib.import_module("grayai." + init.parent.name)
        for name in domain.__all__:
            assert getattr(domain, name).__module__.startswith(domain.__name__ + ".")
