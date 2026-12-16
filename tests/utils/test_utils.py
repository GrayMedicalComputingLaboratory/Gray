import random

import pytest
import torch

import grayai.utils as u


def test_state():
    s = u.capture_rng_state()
    value = torch.rand(3)
    u.restore_rng_state(s)
    assert torch.equal(torch.rand(3), value)
    old = random.getstate()
    with u.temporary_seed(11):
        u.seed_worker(0)
        random.random()
    assert random.getstate() == old
    assert u.resolve_device("cpu").type == "cpu"
    assert u.map_tensors({"k": ([torch.ones(1)], 2)}, lambda x: x + 1)["k"][0][0] == 2
    assert u.version_at_least("torch", "2.0")
    assert u.system_info()["python"]
    assert u.format_bytes(1048576) == "1.00 MiB"
    assert u.get_logger("t").name == "grayai.t"
    assert u.Stopwatch().elapsed() >= 0
    with pytest.raises(TypeError):
        u.require_tensor(1)
    with pytest.raises(ModuleNotFoundError, match="grayai"):
        u.optional("grayai_missing_provider", "example")
