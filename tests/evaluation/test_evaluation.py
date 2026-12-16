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


def test_oof_statistics_across_folds():
    folds = e.cross_validation(6, 3, seed=10)
    expected = {str(i): fold for fold, (_, valid) in enumerate(folds) for i in valid}
    collector = e.OOFCollector(expected)
    for fold, (train, valid) in enumerate(folds):
        assert set(train).isdisjoint(valid)
        collector.add(fold, [str(i) for i in valid], [float(i) for i in valid])
    predictions = collector.finalize()
    assert predictions == {str(i): float(i) for i in range(6)}
    stats = e.summarize(predictions.values())
    assert stats == pytest.approx(
        {"mean": 2.5, "median": 2.5, "std": (35 / 12) ** 0.5, "minimum": 0, "maximum": 5}
    )
    with pytest.raises(ValueError):
        e.summarize([1.0, float("nan")])


def test_confidence_interval():
    pytest.importorskip("scipy.stats")
    assert e.confidence_interval([1.0, 2.0, 3.0]) == pytest.approx((-0.484138, 4.484138))
    with pytest.raises(ValueError):
        e.confidence_interval([1.0])


def test_compare():
    assert e.find_threshold(torch.ones(1), [0.2, 0.1], lambda x: 1) == (0.1, 1)
    assert e.compare_predictions({"a": 1, "b": 2}, {"a": 0, "b": 2}) == (["b"], ["a"])
    assert e.compare_experiments({"a": 1}, {"a": 2})["mean"] == 1
    with pytest.raises(ValueError):
        e.calibrate([0, 1], [0, 1], [0], fit_ids=["a", "b"], query_ids=["a"])
