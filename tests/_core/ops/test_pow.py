import pytest
from helpers import check_backward, exact, make

from axon import f16, f32, i64
from axon._core.backend import Backend
from axon._core.ops.pow import Pow
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)


def test_powers(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3], [4, 5, 6]], f32, B, K)
    assert (x**2).to_list() == [[1, 4, 9], [16, 25, 36]]
    assert (2**x).to_list() == [[2, 4, 8], [16, 32, 64]]

    y = x ** make(backend, [0, 1, 2], f32, K)
    assert y.to_list() == [[1, 2, 9], [1, 5, 36]]
    assert repr(y.shape) == "(B=2, K=3)"

    root = make(backend, [4, 9], f16, B) ** 0.5
    assert root.dtype is backend.dtype_of(root._data) is f16
    assert root.to_list() == [2, 3]


def test_integers(backend: Backend) -> None:
    with pytest.raises(TypeError, match=r"\*\* of i64: use \.astype\(f32\)"):
        make(backend, [1, 2], i64, B) ** 2  # ty: ignore[unsupported-operator]


def test_backward() -> None:
    check_backward(Pow, exact([[1, 2, 3], [4, 5, 6]], B, K), exact([-1, 0, 0.5], K))
    check_backward(Pow, exact([1, 2, 3], K), exact(2))


@pytest.mark.parametrize(("base", "expected"), [(0, [0, 1, 0]), (-3, [0, 1, -6])])
def test_backward_without_log(backend: Backend, base: float, expected: list[float]) -> None:
    op = Pow()
    op.forward(make(backend, [base] * 3, f32, K), make(backend, [0, 1, 2], f32, K))
    ga, gb = op.backward(make(backend, [1, 1, 1], f32, K))
    assert ga.to_list() == expected
    assert gb.to_list() == [0, 0, 0]
