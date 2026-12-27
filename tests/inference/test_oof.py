import builtins
import csv

import pytest
import torch

from grayai.evaluation import OOF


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
    assert "📊 OOF" in out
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
    oof.update(2, torch.ones(1), score=0.9, loss=0.1)
    oof.update(1, torch.ones(1), score=0.7, loss=0.5)
    oof.update(2, torch.ones(1))
    assert oof.compute().folds.tolist() == [2, 1, 2]
    out = capsys.readouterr().out
    assert out.startswith("📊 OOF | ")
    assert "1 | 1 | 0.7000 | 0.5000" in out and "2 | 2 | 0.9000 | 0.1000" in out
    assert "Mean |  | 0.8000 | 0.3000" in out and "Std |  | 0.1000 | 0.2000" in out
    assert "Total validation samples: 3" in out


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


def test_fold_metrics_and_csv(tmp_path, capsys):
    oof = OOF(summary=True)
    oof.update(3, torch.ones(2), score=torch.tensor(0.75, requires_grad=True), loss=0.5)
    oof.update(3, torch.ones(1), score=0.75)
    oof.update(1, torch.ones(1), score=0.25, loss=torch.tensor(0.25))
    result = oof.compute()
    assert result.folds.tolist() == [3, 3, 3, 1]
    out = capsys.readouterr().out
    assert "Score" in out and "Loss" in out
    mean_row = next(line for line in out.splitlines() if "Mean" in line)
    std_row = next(line for line in out.splitlines() if "Std" in line)
    assert "0.5000" in mean_row and "0.3750" in mean_row
    assert "0.2500" in std_row and "0.1250" in std_row
    path = oof.save(tmp_path / "oof.csv")
    assert path.read_text().splitlines()[0] == "fold,pred"
    oof.reset()
    oof.update(3, torch.ones(1), loss=0.75)
    oof.update(4, torch.ones(1))
    oof.compute()
    out = capsys.readouterr().out
    assert "Score" not in out and "Loss" in out
    assert out.count("0.7500") == 2 and "0.0000" in out


@pytest.mark.parametrize("bad", [True, float("inf"), float("nan"), torch.ones(2)])
def test_invalid_fold_metric(bad):
    oof = OOF()
    with pytest.raises(ValueError, match="score"):
        oof.update(1, torch.ones(1), score=bad)
    oof.update(1, torch.ones(1), loss=0.25)
    with pytest.raises(ValueError, match="conflicting loss"):
        oof.update(1, torch.ones(1), score=0.5, loss=0.1)
    oof.update(1, torch.ones(1), score=0.75)
    assert oof.compute().folds.tolist() == [1, 1]


def test_callable_saves_each_fold(tmp_path, capsys):
    folder = tmp_path / "run"
    oof = OOF(output_dir=folder, summary=True)
    logits = torch.tensor([0.75, 0.25])
    targets = torch.tensor([1, 0])
    oof(2, logits, targets, score=0.75, loss=0.5)
    predictions = folder / "oof.csv"
    summary = folder / "oof_summary.csv"
    assert predictions.read_text().splitlines() == ["fold,target,pred", "2,1,0.75", "2,0,0.25"]
    assert summary.read_text().splitlines()[-1] == "Total,2,,"
    assert capsys.readouterr().out.count("Mean") == 1

    result = oof(1, logits[:1], targets[:1], score=0.25, loss=0.25)
    assert result.folds.tolist() == [2, 2, 1]
    assert predictions.read_text().splitlines()[-1] == "1,1,0.75"
    assert summary.read_text().splitlines() == [
        "fold,validation,score,loss",
        "1,1,0.25,0.25",
        "2,2,0.75,0.5",
        "Mean,,0.5,0.375",
        "Std,,0.25,0.125",
        "Total,3,,",
    ]
    assert capsys.readouterr().out.count("Mean") == 1
    result = oof(2, logits[1:], targets[1:], score=0.5)
    assert result.folds.tolist() == [1, 2]
    assert "2,1,0.5," in summary.read_text()
    assert len(predictions.read_text().splitlines()) == 3


def test_callable_defaults(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    oof = OOF()
    oof(0, torch.tensor([[1.0, -2.0]]), ids=["case"])
    assert (tmp_path / "oof.csv").read_text().splitlines() == [
        "id,fold,pred_0,pred_1",
        "case,0,1.0,-2.0",
    ]
    assert (tmp_path / "oof_summary.csv").read_text().splitlines() == [
        "fold,validation",
        "0,1",
        "Total,1",
    ]
    assert capsys.readouterr().out == ""


def test_callable_failed_save_keeps_previous_fold(tmp_path, monkeypatch):
    oof = OOF(tmp_path)
    oof(1, torch.ones(1), score=0.5)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="CSV"):
        oof(1, torch.ones(2, 2, 3))
    with pytest.raises(ValueError, match="score"):
        oof(1, torch.ones(2), score=float("nan"))
    replace = type(tmp_path).replace

    def fail_predictions(path, target):
        if target.name == "oof.csv":
            raise PermissionError("locked")
        return replace(path, target)

    monkeypatch.setattr(type(tmp_path), "replace", fail_predictions)
    with pytest.raises(PermissionError, match="locked"):
        oof(2, torch.ones(2), score=0.75)
    assert oof.compute().folds.tolist() == [1]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original
