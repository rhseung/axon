import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import Tensor, bf16, f16, f32, i64
from axon._core.backend import Backend
from axon._core.ops.where import Where
from axon._core.shape import Axis, ShapeError

B, K, T = Axis("B", 2), Axis("K", 3), Axis("T", 2)
MASK = [True, False, True]


def test_picks_by_mask(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3], [4, 5, 6]], f32, B, K)
    m = make(backend, MASK, ax.bool, K)
    y = x.where(m, float("-inf"))

    assert y.to_list() == [[1, float("-inf"), 3], [4, float("-inf"), 6]]
    assert repr(y.shape) == "(B=2, K=3)"
    assert x.where(m, make(backend, [7, 8, 9], f32, K)).to_list() == [[1, 8, 3], [4, 8, 6]]


def test_every_input_broadcasts(backend: Backend) -> None:
    x, other = make(backend, [1, 2, 3], f16, K), make(backend, 0, bf16)
    y = x.where(make(backend, [MASK, MASK], ax.bool, B, K), other)  # ty: ignore[no-matching-overload]
    assert y.to_list() == [[1, 0, 3], [1, 0, 3]]
    assert y.dtype is backend.dtype_of(y._data) is f32


def test_errors(backend: Backend) -> None:
    x = make(backend, [1, 2], f32, B)

    with pytest.raises(TypeError, match="cond f32, expected bool"):
        x.where(x, 0)  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError, match="other list"):
        x.where(x > 0, [0, 0])  # ty: ignore[no-matching-overload]
    with pytest.raises(ShapeError, match="B=2 != T=2"):
        x.where(make(backend, [True, False], ax.bool, T), 0)
    with pytest.raises(TypeError, match=r"astype\(f32\)"):
        x.where(x > 0, make(backend, [1, 2], i64, B))  # ty: ignore[no-matching-overload]


def test_backward(backend: Backend) -> None:
    a, b = exact([[1, 2, 3], [4, 5, 6]], B, K), exact([7, 8, 9], K)
    m = Tensor.from_list([[True, False, True], [False, False, True]], ax.bool)._renamed(a.shape)
    check_backward(Where, a, m, b)
    check_backward(Where, b, m, a)

    op = Where()  # an infinite gradient stays on its side
    x = make(backend, [1, 2], f32, B)
    op.forward(x, x < 2, x)
    gx, _, gother = op.backward(make(backend, [float("inf"), 1], f32, B))

    assert gx.to_list() == [float("inf"), 0]
    assert gother.to_list() == [0, 1]
