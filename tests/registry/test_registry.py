import pytest

from grayai.registry import Registry


def test_factory():
    r = Registry()

    @r.register("add")
    def add(a, b):
        return a + b

    assert r.build("add", a=1, b=2) == 3
    assert r.names() == ("add",)
    with pytest.raises(KeyError):
        Registry().build("add")
    with pytest.raises(TypeError):
        r.build("add", z=3)
    with pytest.raises(ValueError):
        r.register("add")(add)
    r.discover("grayai.testing", allow=set())
