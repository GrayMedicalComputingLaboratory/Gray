import functools
import operator

import pytest
import torch

import grayai.data as d


def test_splits():
    ids = [0, 0, 1, 1, 2, 2]
    for kw in [{}, {"groups": ids}, {"labels": ids}]:
        parts = d.split_indices(6, **kw)
        assert sorted(functools.reduce(operator.iadd, parts, [])) == list(range(6))
        assert parts == d.split_indices(6, **kw)
    left, right = d.stratified_split(ids)
    assert not set(left) & set(right)
    a, b = d.split_indices(6, groups=ids)
    assert not {ids[i] for i in a} & {ids[i] for i in b}
    with pytest.raises(ValueError):
        d.split_indices(2, groups=[0, 0])
    with pytest.raises(ValueError):
        d.split_indices(3, labels=[0, 0, 1])


def test_sampling():
    assert list(d.BalancedSampler([1, 1, 2])) == list(d.balanced_sampler([1, 1, 2]))
    with pytest.raises(ValueError):
        d.weighted_sampler([-1, 1])
    assert (
        d.hard_negatives(torch.tensor([1, 5, 4]), torch.tensor([True, False, True]), 1).item() == 2
    )
    ds = d.IndexedDataset([1, 2], ["a", "b"])
    assert len(ds) == 2
    assert next(iter(d.make_loader(ds, indices=[1])))[0][0] == "b"
    padded, lengths = d.pad_collate([torch.ones(2), torch.ones(1)])
    assert d.batch_to(padded, "cpu").shape == (2, 2)
    assert d.tensor_stats(lengths)["mean"] == 1.5


def test_manifest(tmp_path):
    path = tmp_path / "a.json"
    rows = [{"id": 1}, {"id": 2}]
    d.save_manifest(path, rows)
    assert d.load_manifest(path) == rows
    with pytest.raises(ValueError):
        d.inspect_dataset(rows * 2)
