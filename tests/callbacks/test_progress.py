import logging
import re
from io import StringIO

import pytest
import torch

from grayai.callbacks import ProgressBar, RichModelSummary


@pytest.fixture(autouse=True)
def terminal_environment(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")


def make_console(terminal=False, legacy_windows=False):
    console = pytest.importorskip("rich.console").Console
    return console(
        file=StringIO(),
        force_terminal=terminal,
        force_interactive=terminal,
        legacy_windows=legacy_windows,
        color_system="standard" if terminal else None,
        no_color=False,
        width=160,
    )


@pytest.mark.parametrize("depth", [0, 1, 2, -1])
def test_model_summary_depth_and_counts(depth):
    console = make_console()
    model = torch.nn.Module()
    model.encoder = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU())
    model.head = torch.nn.Linear(32, 32, bias=False)
    model.head.weight = model.encoder[0].weight
    model.head.requires_grad_(False)
    model.register_buffer("mask", torch.ones(8))
    model.offset = torch.nn.Parameter(torch.zeros(3))
    RichModelSummary(max_depth=depth, console=console).show(model)
    output = console.file.getvalue()
    assert all(header in output for header in ("Layer", "Type", "Parameters"))
    assert re.search(r"Total.*1,059", output)
    assert ("encoder" in output) == (depth != 0)
    assert ("encoder.0" in output) == (depth in (2, -1))
    if depth:
        assert re.search(r"encoder .*Sequential.*1,056", output)
        assert re.search(r"head .*Linear.*1,024", output)


@pytest.mark.parametrize("legacy_windows", [False, True])
def test_model_summary_job_log(tmp_path, monkeypatch, legacy_windows):
    console = make_console(terminal=True, legacy_windows=legacy_windows)
    path = tmp_path / "training.log"
    job = logging.FileHandler(path, encoding="utf-8", delay=True)
    job.name = "file"
    monkeypatch.setattr(logging.getLogger(), "handlers", [job])
    try:
        RichModelSummary(console=console).show(torch.nn.Sequential(torch.nn.Linear(4, 2)))
    finally:
        job.close()
    terminal = console.file.getvalue()
    assert "\x1b[" in terminal
    plain = path.read_text(encoding="utf-8")
    assert plain == re.sub(r"\x1b\[[0-9;]*m", "", terminal)
    assert "🧠 Model Summary" in plain
    assert plain.count("Total") == 1 and re.search(r"Total.*10", plain)


def test_epoch_summary_and_checkpoint():
    console = make_console()
    bar = ProgressBar(objective="loss", monitor="val/dice", console=console)
    with bar.display(fold=0):
        bar.begin_epoch(0, 5, 0.001)
        assert list(bar.wrap(range(3), 3, "train")) == [0, 1, 2]
        bar.record("val", {"dice": 0.7})
        bar.record("train", {"loss": 0.123456, "loss_best": 0.1})
        bar.record("val", {"loss": 0.2, "dice": 0.875})
        bar.end_epoch(2.34, best=True)
        bar.show_checkpoint("models/[best].pt")
        bar.record("test", {"dice": 0.86})
        bar.begin_epoch(1, 5, 0.0005)
        bar.record("train", {"loss": 0.1})
        bar.end_epoch(1)
    assert console.file.getvalue().splitlines() == [
        "📈 Fold 0 | Epoch 01/05 | Train loss=0.1235 | Valid loss=0.2000 dice=0.8750"
        " | lr=0.001 | 2.3s | 🏆 Best",
        "💾 Fold 0 | Best checkpoint: models/[best].pt",
        "📊 Fold 0 | TEST | dice=0.8600",
        "📈 Fold 0 | Epoch 02/05 | Train loss=0.1000 | lr=0.0005 | 1.0s |",
    ]


def test_live_styles_and_nested_validation():
    console = make_console(terminal=True)
    bar = ProgressBar(monitor="val/dice", console=console)
    with bar.display(2):
        bar.begin_epoch(1, 12, 0.001)
        for batch in bar.wrap(range(2), 2, "train"):
            assert list(bar.wrap([batch], 1, "val")) == [batch]
        assert "🔍" not in console.file.getvalue()
        assert list(bar.wrap([1], 1, "val")) == [1]
        bar.record("train", {"loss": 0.25})
        bar.record("val", {"dice": 0.8})
        bar.end_epoch(3, best=True)
    raw = console.file.getvalue()
    plain = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", raw)
    assert "🚀 Fold 2 | Train Epoch 02/12" in plain
    assert "🔍 Fold 2 | Valid Epoch 02/12" in plain
    assert "2/2" in plain and "100%" in plain and "ETA" in plain
    for code, text in [(96, "Fold 2"), (94, "Epoch"), (91, "loss="), (92, "dice="), (93, "🏆")]:
        assert f"\x1b[1;{code}m{text}" in raw


@pytest.mark.parametrize("live,parallel", [(False, False), (True, True)])
def test_quiet_display_keeps_summary(live, parallel):
    console = make_console(terminal=True)
    bar = ProgressBar(live=live, console=console)
    with bar.display(parallel=parallel):
        bar.begin_epoch(0, 1, 0.1)
        bar.step(1)
        assert list(bar.wrap([42], None, "train")) == [42]
        assert not console.file.getvalue()
        bar.record("train", {"loss": 0.2})
        bar.end_epoch(2)
    assert console.file.getvalue().count("loss=0.2000") == 1


def test_log_filters_and_exception_cleanup(tmp_path, monkeypatch):
    console = make_console(terminal=True)
    bar = ProgressBar(console=console)
    stream = logging.StreamHandler(console.file)
    path = tmp_path / "training.log"
    job = logging.FileHandler(path, encoding="utf-8", delay=True)
    job.name = "file"
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [stream, job])
    details = logging.LoggerAdapter(root, {"epoch_detail": True})

    def broken():
        yield 1
        raise ValueError("bad batch")

    try:
        with pytest.raises(ValueError, match="bad batch"), bar.display():
            details.warning("hidden")
            list(bar.wrap(broken(), 2, "train"))
        with bar.display():
            bar.record("test", {"loss": 0.5})
            root.warning("ordinary message")
            list(bar.wrap([1], 1, "val"))
        details.warning("restored")
        assert root.handlers == [stream, job]
        assert not stream.filters and not job.filters
    finally:
        job.close()
    raw = console.file.getvalue()
    assert "hidden" not in raw and "restored" in raw and "🔍" in raw
    assert path.read_text(encoding="utf-8").splitlines() == [
        "📊 TEST | loss=0.5000",
        "ordinary message",
        "restored",
    ]


def test_disabled_without_rich(monkeypatch, capsys):
    def unexpected_import(*args):
        pytest.fail("disabled progress must not import Rich")

    monkeypatch.setattr("grayai.callbacks.logging.import_module", unexpected_import)
    bar = ProgressBar(enabled=False)
    with bar.display():
        bar.begin_epoch(0, 1, 0.1)
        assert list(bar.wrap([1], 1, "train")) == [1]
        bar.step(1)
        bar.record("train", {"loss": 1})
        bar.end_epoch(1)
        bar.show_checkpoint("best.pt")
    bar.close()
    assert capsys.readouterr() == ("", "")


def test_manual_progress():
    console = make_console(terminal=True)
    bar = ProgressBar(total=3, console=console)
    bar.step(1)
    bar.step(3)
    bar.close()
    bar.close()
    assert "3/3" in console.file.getvalue()


def test_logging_exports():
    from grayai.callbacks import RichModelSummary
    from grayai.callbacks import logging as training_logs

    assert training_logs.ProgressBar is ProgressBar
    assert training_logs.RichModelSummary is RichModelSummary


def test_progress_bar_alias():
    from grayai.callback import progress_bar

    assert progress_bar is ProgressBar
    with progress_bar(total=2, enabled=False).display() as bar:
        assert list(bar.wrap([1, 2], total=2, label="train")) == [1, 2]
