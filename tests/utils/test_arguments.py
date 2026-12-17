import argparse
import sys
from types import SimpleNamespace

import pytest

from grayai.utils import parse_args


def test_kernel_arguments(monkeypatch):
    shell = SimpleNamespace(kernel=object())
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: shell))
    argv = ["ipykernel_launcher.py", "-f", "kernel-123.json"]
    monkeypatch.setattr(sys, "argv", argv.copy())
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    assert parse_args(parser).epochs == 3
    assert parse_args(parser, ["--epochs", "5"]).epochs == 5
    assert sys.argv == argv
    parser.add_argument("--data", required=True)
    with pytest.raises(SystemExit):
        parse_args(parser)


@pytest.mark.parametrize("ipython", [None, SimpleNamespace(get_ipython=lambda: object())])
def test_script_and_terminal(monkeypatch, ipython):
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setattr(sys, "argv", ["run.py", "--epochs", "6"])
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    assert parse_args(parser).epochs == 6
    assert parse_args(parser, []).epochs == 3
    with pytest.raises(SystemExit):
        parse_args(parser, ["--epocs", "7"])
