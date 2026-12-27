"""Check a freshly built wheel and source archive without importing the checkout."""

import sys
import tarfile
import zipfile
from pathlib import Path


def check(directory: Path) -> None:
    (wheel,) = directory.glob("*.whl")
    (source,) = directory.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert "grayai/py.typed" in names
        assert all(
            name.startswith(("grayai/", wheel.name.split("-py3")[0] + ".dist-info/"))
            for name in names
        )
        domains = {
            p.split("/")[1] for p in names if p.count("/") == 2 and p.endswith("/__init__.py")
        }
        assert domains == {
            "callbacks",
            "checkpoint",
            "evaluation",
            "inference",
            "utils",
            "dicom",
            "wsi",
        }
    with tarfile.open(source) as archive:
        files = archive.getnames()
        assert all("/source/gray/" not in f and "test_project_init" not in f for f in files)
        for path in ("utils/seed", "checkpoint/save", "checkpoint/weights", "evaluation/oof"):
            assert any(p.endswith(f"/src/grayai/{path}.py") for p in files)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
