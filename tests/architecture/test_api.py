import ast
import importlib
import subprocess
import sys
from pathlib import Path

import grayai


def test_imports():
    allowed = {
        "utils": "",
        "registry": "",
        "losses": "",
        "optim": "utils registry",
        "io": "utils",
        "data": "utils io",
        "evaluation": "utils io data",
        "profiling": "utils",
        "callbacks": "utils optim profiling io",
        "inference": "utils io",
        "visualization": "utils",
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
                    if node.module and node.module.startswith("grayai."):
                        assert node.module.split(".")[1] in deps.split()
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("grayai."):
                            assert alias.name.split(".")[1] in deps.split()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,grayai;assert 'torch' not in sys.modules;import grayai.callbacks,grayai.visualization;assert not set(sys.modules)&{'swanlab','wandb','matplotlib.pyplot','tensorboard'}",
        ],
        check=True,
    )
