import pytest
from helpers import make

from axon import f16, f32, i64
from axon._core.backend import Backend
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 4)


def test_var(backend: Backend) -> None:
    x = make(backend, [[1, 1, 3, 3], [2, 2, 2, 2]], f32, B, K)
    assert x.var(K).to_list() == [1, 0]
    assert x.var().item() == 0.5
    assert repr(x.var(K, keep=True).shape) == "(B=2, 1)"


def test_f16(backend: Backend) -> None:
    y = make(backend, [-200, 200, -200, 200], f16, K).var(K)
    assert y.dtype is f16
    assert y.item() == 40000


def test_integers(backend: Backend) -> None:
    with pytest.raises(TypeError, match="var of i64"):
        make(backend, [1, 2, 3, 4], i64, K).var()  # ty: ignore[no-matching-overload]
