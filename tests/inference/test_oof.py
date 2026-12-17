import builtins

import pytest
import torch

from grayai.inference import oof, oof_summary


def test_oof_order_and_summary(capsys):
    folds = torch.tensor([7, 2, 7, 5, 2, 7])
    seen = []

    def fit_predict(train, valid):
        assert torch.is_grad_enabled()
        assert train.dtype == valid.dtype == torch.long
        assert torch.equal(torch.cat((train, valid)).sort().values, torch.arange(len(folds)))
        assert (folds[train] != folds[valid[0]]).all()
        assert (folds[valid] == folds[valid[0]]).all()
        seen.append(valid.tolist())
        return torch.stack((valid, valid + 1), 1).float().requires_grad_()

    result = oof(folds, fit_predict)
    assert seen == [[1, 4], [3], [0, 2, 5]]
    assert capsys.readouterr().out == ""
    assert not result.requires_grad
    assert result.tolist() == [[i, i + 1] for i in range(6)]
    torch.testing.assert_close(oof(folds.tolist(), fit_predict, summary=True), result)
    report = capsys.readouterr().out
    assert "Validation" in report and "Total" in report and "6" in report
    assert oof_summary(folds) is None
    assert capsys.readouterr().out == report


def test_plain_summary(monkeypatch, capsys):
    original = builtins.__import__

    def no_rich(name, *args, **kwargs):
        if name == "rich":
            raise ImportError
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rich)
    oof_summary([1, 1, 2])
    report = capsys.readouterr().out
    assert (
        "1 | 1 | 2" in report and "2 | 2 | 1" in report and "Total validation samples: 3" in report
    )


def test_oof_train_only():
    values = torch.tensor([1.0, 2.0, 3.0, 5.0])

    def fit_predict(train, valid):
        return values[train].mean().expand(len(valid))

    assert oof([0, 1, 0, 1], fit_predict).tolist() == [3.5, 2.0, 3.5, 2.0]


@pytest.mark.parametrize("folds", [[], [1, 1], [-1, 0], [[0, 1]], [0.0, 1.0], [False, True]])
def test_bad_folds(folds):
    with pytest.raises(ValueError):
        oof(folds, lambda *_: pytest.fail("unexpected call"))


@pytest.mark.parametrize(
    "bad",
    [torch.tensor(1), None, torch.zeros(3), torch.zeros(2, 2), torch.zeros(2, dtype=torch.int64)],
)
def test_bad_predictions(bad):
    results = iter([torch.zeros(2), bad])
    with pytest.raises(ValueError, match="fold 1"):
        oof([0, 1, 1, 0], lambda *_: next(results))
