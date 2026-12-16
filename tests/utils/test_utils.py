import pytest

import grayai.utils as u


def test_environment():
    assert u.version_at_least("torch", "2.0")
    assert set(u.system_info()) == {"python", "system", "torch", "cuda"}
    assert u.format_bytes(1048576) == "1.00 MiB"
    assert u.get_logger("t").name == "grayai.t"
    assert u.Stopwatch().elapsed() >= 0
    with pytest.raises(ModuleNotFoundError, match="grayai"):
        u.optional("grayai_missing_provider", "example")
