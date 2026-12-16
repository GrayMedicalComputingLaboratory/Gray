import pytest
import torch

import grayai.evaluation as e


def test_folds():
    assert len(e.cross_validation(5, 2)) == 2
    o = e.OOFCollector({"a": 0, "b": 1})
    o.add(1, ["b"], [2])
    with pytest.raises(ValueError):
        o.finalize()
    with pytest.raises(ValueError):
        o.add(1, ["b"], [2])
    o.add(0, ["a"], [1])
    assert list(o.finalize().values()) == [1, 2]
    with pytest.raises(ValueError):
        e.assemble_oof({"a": 1}, [("a", 0, 1)])


def test_compare():
    assert e.find_threshold(torch.ones(1), [0.2, 0.1], lambda x: 1) == (0.1, 1)
    assert e.compare_predictions({"a": 1, "b": 2}, {"a": 0, "b": 2}) == (["b"], ["a"])
    assert e.compare_experiments({"a": 1}, {"a": 2})["mean"] == 1
    with pytest.raises(ValueError):
        e.calibrate([0, 1], [0, 1], [0], fit_ids=["a", "b"], query_ids=["a"])
