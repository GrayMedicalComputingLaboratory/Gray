import random

import pytest
import torch
import torch.distributed as dist
from torch.utils.data import TensorDataset

from grayai import seed_everything
from grayai.data import make_loader
from grayai.utils import capture_rng_state, restore_rng_state, seed_worker, temporary_seed


@pytest.fixture(autouse=True)
def restore_settings():
    state = capture_rng_state()
    mode = torch.get_deterministic_debug_mode()
    cudnn = torch.backends.cudnn
    flags = cudnn.deterministic, cudnn.benchmark
    try:
        import numpy as np
    except ImportError:
        np = None
    numpy_state = np.random.get_state() if np is not None else None
    try:
        yield
    finally:
        restore_rng_state(state)
        if np is not None:
            np.random.set_state(numpy_state)
        torch.set_deterministic_debug_mode(mode)
        cudnn.deterministic, cudnn.benchmark = flags


def test_seed_repeats_independent_generators():
    def sample(seed):
        generator = seed_everything(seed)
        assert generator is not torch.default_generator
        return random.random(), torch.rand(3).tolist(), torch.rand(4, generator=generator).tolist()

    assert sample(42) == sample(42)
    assert sample(42) != sample(43)


@pytest.mark.parametrize("available", [False, True])
def test_rank_offset_without_group(monkeypatch, available):
    monkeypatch.setenv("RANK", "7")
    monkeypatch.setattr(dist, "is_available", lambda: available)
    if available:
        monkeypatch.setattr(dist, "is_initialized", lambda: False, raising=False)
    monkeypatch.setattr(dist, "get_rank", lambda: pytest.fail("no process group"), raising=False)
    assert seed_everything(42, rank_offset=True).initial_seed() == 42


@pytest.mark.parametrize("seed,expected", [(42, 47), (-2, 3), (2**64 - 1, 4)])
def test_rank_offset_uses_global_rank(monkeypatch, seed, expected):
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(dist, "get_rank", lambda: 5, raising=False)

    def sample(base, **kwargs):
        generator = seed_everything(base, **kwargs)
        return generator.initial_seed(), random.random(), torch.rand(3).tolist()

    assert sample(seed, rank_offset=True) == sample(expected)
    assert sample(seed)[0] == seed % 2**64


def test_rank_offset_numpy(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(dist, "get_rank", lambda: 2, raising=False)
    seed_everything(2**32 - 1, rank_offset=True)
    assert np.random.rand() == np.random.RandomState(1).rand()


def test_rank_offset_rejects_non_boolean():
    with pytest.raises(TypeError, match="rank_offset"):
        seed_everything(42, rank_offset=1)


def test_numpy_auto_and_opt_out():
    np = pytest.importorskip("numpy")
    seed_everything(2**32 + 7)
    first = np.random.rand()
    seed_everything(7, numpy=True)
    assert np.random.rand() == first
    expected = np.random.rand()
    seed_everything(7)
    np.random.rand()
    seed_everything(9, numpy=False)
    with temporary_seed(13):
        torch.rand(2)
    assert np.random.rand() == expected


def test_optional_numpy(monkeypatch):
    monkeypatch.setattr("grayai.utils.random.find_spec", lambda name: None)
    monkeypatch.setattr("grayai.utils.random.optional", lambda *args: pytest.fail("NumPy import"))
    seed_everything(12)
    seed_worker(0)


def test_determinism_is_opt_in():
    cudnn = torch.backends.cudnn
    cudnn.benchmark = True
    seed_everything(3)
    assert cudnn.benchmark
    seed_everything(3, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    assert cudnn.deterministic and not cudnn.benchmark
    seed_everything(4)
    assert torch.are_deterministic_algorithms_enabled()
    seed_everything(3, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()
    assert not cudnn.deterministic


@pytest.mark.parametrize("seed", [True, 1.5, 2**64, -(2**63) - 1])
def test_invalid_seed_keeps_state(seed):
    before = random.getstate()
    with pytest.raises((TypeError, ValueError)):
        seed_everything(seed)
    assert random.getstate() == before


def test_worker_uses_torch_seed(monkeypatch):
    np = pytest.importorskip("numpy")

    def sample(seed):
        monkeypatch.setattr(torch, "initial_seed", lambda: seed)
        seed_worker(0)
        return random.random(), np.random.rand()

    seed = 2**32 + 7
    expected = random.Random(seed).random(), np.random.RandomState(7).rand()
    assert sample(seed) == sample(seed) == expected
    assert sample(seed + 1) != expected


def test_worker_reproducibility():
    def run(seed):
        loader = make_loader(
            TensorDataset(torch.arange(12)),
            generator=seed_everything(seed),
            shuffle=True,
            num_workers=2,
            multiprocessing_context="spawn",
            worker_init_fn=seed_worker,
            batch_size=None,
        )
        return [index.item() for (index,) in loader]

    rows = run(42)
    assert rows == run(42)
    assert sorted(rows) == list(range(12))
    assert rows != run(43)
