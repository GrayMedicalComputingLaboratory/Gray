import weakref
from types import SimpleNamespace

import pytest
import torch

from grayai.utils import release_memory, resolve_device, system_info


def test_basic_info_skips_probe(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected probe"))
    assert set(system_info()) == {"system", "python", "torch", "cuda"}
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")


@pytest.mark.parametrize("kind", ["cuda", "xpu", "mps", "cpu"])
def test_device_preference_and_cleanup(monkeypatch, kind):
    calls = []
    monkeypatch.setattr("grayai.utils.device.gc.collect", lambda: calls.append("gc"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: kind == "cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 9000)
    props = SimpleNamespace(name="Example", total_memory=8 * 2**30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    xpu = SimpleNamespace(
        is_available=lambda: kind in {"cuda", "xpu"},
        device_count=lambda: 1,
        get_device_properties=lambda i: props,
        empty_cache=lambda: calls.append("xpu"),
    )
    monkeypatch.setattr(torch, "xpu", xpu, raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: kind != "cpu")
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"))
    assert resolve_device().type == kind
    assert release_memory(object(), object()) == [None, None]
    assert calls == (["gc"] if kind == "cpu" else ["gc", kind])
    info = system_info(detailed=True)
    assert info["device"] == kind
    assert info["cuda_available"] == str(kind == "cuda")
    if kind in {"cuda", "xpu"}:
        assert info[f"{kind}:0"] == "Example (8.00 GiB)"
    if kind == "cuda":
        assert info["cudnn"] == "9000"
        assert resolve_device(1) == torch.device("cuda:1")
    else:
        with pytest.raises(ValueError):
            resolve_device("cuda")


def test_invalid_indices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    for spec in (1, -1, 256, "cuda:256", "bogus", torch.device("cuda:1")):
        with pytest.raises(ValueError):
            resolve_device(spec)
    with pytest.raises(TypeError):
        resolve_device(True)


def test_release_live_reference():
    tensor = torch.ones(2)
    other = tensor
    ref = weakref.ref(tensor)
    (tensor,) = release_memory(tensor, device="cpu")
    assert tensor is None and ref() is other
    del other
    assert release_memory(device="cpu") == []
    assert ref() is None
