import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import Tensor, bf16, f16, f32
from axon._core.backend import Backend
from axon._core.ops.concat import Concat
from axon._core.shape import Axis, ShapeError

B, T, S = Axis("B", 2), Axis("T", 2), Axis("S", 1)


def test_joins_along_one_axis(backend: Backend) -> None:
    a, b = make(backend, [[1, 2], [3, 4]], f16, B, T), make(backend, [[5], [6]], bf16, 2, S)
    y = a.concat(b, T)  # ty: ignore[invalid-argument-type]

    assert y.to_list() == [[1, 2, 5], [3, 4, 6]]
    assert y.dtype is backend.dtype_of(y._data) is f32
    assert repr(y.shape) == "(B=2, 3)"
    assert repr(a.concat(a, 0).shape) == "(4, T=2)"


def test_new_axis_gets_its_name_from_the_hint(backend: Backend) -> None:
    class Twice(ax.Fn):
        def forward[B, T, U = 2 * T](self, x: Tensor[f32, B, T]) -> Tensor[f32, B, U]:
            return x.concat(x, T)

    y = Twice()(make(backend, [[1, 2]], f32, 1, 2))
    assert y.to_list() == [[1, 2, 1, 2]]
    assert repr(y.shape) == "(B=1, U=4)"


def test_errors(backend: Backend) -> None:
    a = make(backend, [[1, 2], [3, 4]], f32, B, T)
    with pytest.raises(ShapeError, match=r"concat \(B=2, T=2\), \(T=2, B=2\), axis 0: B=2 != T=2"):
        a.concat(a.transpose(B, T), T)
    with pytest.raises(ShapeError, match="different number of axes"):
        a.concat(make(backend, [1, 2], f32, B), T)


def test_backward() -> None:
    check_backward(lambda: Concat(T), exact([[1, 2], [3, 4]], B, T), exact([[5], [6]], B, S))
    check_backward(lambda: Concat(0), exact([[1, 2]], S, T), exact([[1, 2], [3, 4]], B, T))
