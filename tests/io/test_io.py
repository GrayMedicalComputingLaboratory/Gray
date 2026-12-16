import pytest
import torch

from grayai import io


def test_save(tmp_path):
    path = tmp_path / "a.pt"
    io.save_checkpoint(path, {"v": 1})
    with pytest.raises(RuntimeError), io.atomic_path(path) as tmp:
        tmp.write_bytes(b"bad")
        raise RuntimeError()
    assert io.load_checkpoint(path)["state"]["v"] == 1
    io.save_weights(path, {"x": torch.ones(2)})
    assert io.load_weights(path, shapes={"x": (2,)})["x"].sum() == 2
    with pytest.raises(ValueError):
        io.load_weights(path, shapes={})
    with pytest.raises(ValueError):
        io.load_checkpoint(path)


@pytest.mark.parametrize("ext", [".json", ".yaml"])
def test_config(tmp_path, ext):
    if ext == ".yaml":
        pytest.importorskip("yaml")
    path = tmp_path / ("c" + ext)
    io.save_config(path, {"中文": [1, 2]})
    assert io.load_config(path) == {"中文": [1, 2]}


def test_cache(tmp_path):
    pytest.importorskip("filelock")
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"sample")
    digest = io.sha256(a)
    for _ in range(2):
        assert io.download(a.as_uri(), b, digest=digest) == b
    with pytest.raises(ValueError):
        io.download(a.as_uri(), b, digest="bad")
    assert io.sha256(b) == digest


def test_image(tmp_path):
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "a.png"
    io.write_image(path, image.new("RGB", (4, 3)))
    assert io.read_image(path).size == (4, 3)
