import builtins
import csv

import pytest
import torch

from grayai.inference import OOF


def test_collect_batches_and_save(tmp_path, capsys):
    oof = OOF()
    preds = torch.tensor([0.75, 0.25], requires_grad=True)
    targets = torch.tensor([1, 0])
    ids = ["病例,1", "002"]
    oof.update(2, preds, targets, ids)
    preds.detach().zero_()
    targets.zero_()
    ids.clear()
    oof.update(1, torch.tensor([0.5]), torch.tensor([1]), [3])
    result = oof.compute()
    assert result.preds.tolist() == [0.75, 0.25, 0.5]
    assert not result.preds.requires_grad and result.preds.device.type == "cpu"
    assert result.targets.tolist() == [1, 0, 1]
    assert result.ids == ["病例,1", "002", 3]
    assert result.folds.tolist() == [2, 2, 1]
    assert capsys.readouterr().out == ""
    path = tmp_path / "out" / "oof.csv"
    assert oof.save(path) == path
    with path.open(encoding="utf-8", newline="") as file:
        assert list(csv.reader(file)) == [
            ["id", "fold", "target", "pred"],
            ["病例,1", "2", "1", "0.75"],
            ["002", "2", "0", "0.25"],
            ["3", "1", "1", "0.5"],
        ]


def test_predictions_only_and_reset(tmp_path, capsys):
    oof = OOF(summary=True)
    oof.update(fold=0, preds=torch.tensor([[0.25, 0.75]]))
    oof.update(fold=0, preds=torch.tensor([[0.5, 0.5]]))
    path = oof.save(tmp_path / "out.csv")
    assert path.read_text().splitlines() == ["fold,pred_0,pred_1", "0,0.25,0.75", "0,0.5,0.5"]
    result = oof.compute()
    out = capsys.readouterr().out
    assert "Validation" in out and "Total" in out and "2" in out
    assert result.targets is None and result.ids is None
    oof.reset()
    assert oof.summary and result.preds.shape == (2, 2)
    with pytest.raises(ValueError):
        oof.compute()
    with pytest.raises(ValueError):
        oof.save(path)
    oof.update(1, torch.ones(1), ids=["x"])
    assert oof.compute().ids == ["x"]


def test_plain_summary(monkeypatch, capsys):
    original = builtins.__import__

    def no_rich(name, *args, **kwargs):
        if name == "rich":
            raise ImportError
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rich)
    oof = OOF(summary=True)
    for fold in (2, 1, 2):
        oof.update(fold, torch.ones(1))
    assert oof.compute().folds.tolist() == [2, 1, 2]
    out = capsys.readouterr().out
    assert "1 | 1" in out and "2 | 2" in out and "Total validation samples: 3" in out


def test_spatial(tmp_path):
    oof = OOF()
    oof.update(4, torch.zeros(2, 3, 5, 6), torch.zeros(2, 5, 6))
    assert oof.compute().preds.shape == (2, 3, 5, 6)
    with pytest.raises(ValueError, match="CSV"):
        oof.save(tmp_path / "maps.csv")


@pytest.mark.parametrize(
    "fold,preds,targets,ids",
    [
        (-1, torch.ones(2), None, None),
        (True, torch.ones(2), None, None),
        (1, torch.tensor(0.9), None, None),
        (1, torch.empty(0), None, None),
        (1, torch.ones(2), torch.ones(1), None),
        (1, torch.ones(2), None, ["a"]),
        (1, torch.ones(2), None, "ab"),
    ],
)
def test_bad_update(fold, preds, targets, ids):
    with pytest.raises(ValueError):
        OOF().update(fold, preds, targets, ids)


def test_failed_update_keeps_previous_results():
    oof = OOF()
    oof.update(1, torch.ones(2), torch.ones(2))
    for preds, targets in [
        (torch.ones(1), None),
        (torch.ones(1, 3), torch.ones(1)),
        (torch.ones(1), torch.ones(1).long()),
    ]:
        with pytest.raises(ValueError):
            oof.update(2, preds, targets)
    assert oof.compute().folds.tolist() == [1, 1]
