import operator
from collections.abc import Callable

import numpy as np
import pytest
from helpers import make

import axon as ax
from axon import DType, Tensor, bf16, f16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.shape import Axis, ShapeError

B, K, T = Axis("B", 2), Axis("K", 3), Axis("T", 2)
OPERATORS = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]

type Compare = Callable[[object, object], Tensor[ax.bool, *tuple[object, ...]]]


@pytest.mark.parametrize("compare", OPERATORS)
def test_compares_each_element(backend: Backend, compare: Compare) -> None:
    x = make(backend, [[1, 2, 3], [3, 2, 1]], f32, B, K)
    b = make(backend, [2, 2, 2], f32, K)

    for y in (compare(x, b), compare(x, 2)):
        assert y.dtype is backend.dtype_of(y._data) is ax.bool
        assert y.to_list() == [[compare(v, 2) for v in row] for row in [[1, 2, 3], [3, 2, 1]]]
        assert repr(y.shape) == "(B=2, K=3)"

    assert compare(2, x).to_list() == [
        [compare(2, v) for v in [1, 2, 3]],
        [compare(2, v) for v in [3, 2, 1]],
    ]


@pytest.mark.parametrize(("a", "b"), [(i32, i64), (f16, bf16), (ax.bool, f32), (ax.bool, i64)])
def test_mixed_dtypes(backend: Backend, a: type[DType], b: type[DType]) -> None:
    x, y = make(backend, [0, 1], a, B), make(backend, [1, 1], b, B)
    assert operator.eq(x, y).to_list() == [False, True]
    assert operator.gt(y, x).to_list() == [True, False]


def test_compares_after_promotion(backend: Backend) -> None:
    x, y = make(backend, [0], i32, 1), make(backend, [2**32], i64, 1)  # equal as i32
    assert operator.eq(x, y).to_list() == [False]


def test_relu(backend: Backend) -> None:
    class ReLU(ax.Fn):
        def forward[D: DType, *S](self, x: Tensor[D, *S]) -> Tensor[D, *S]:
            return x * (x > 0)

    y = ReLU()(make(backend, [-1, 2], f16, B))
    assert y.dtype is f16
    assert y.to_list() == [0, 2]


def test_errors(backend: Backend) -> None:
    x = make(backend, [1, 2], f32, B)
    with pytest.raises(ShapeError, match=r"\(B=2,\) == \(T=2,\), axis 0: B=2 != T=2"):
        x == make(backend, [1, 2], f32, T)  # noqa: B015
    with pytest.raises(TypeError, match=r"i64 > f32: use \.astype\(f32\)"):
        make(backend, [1, 2], i64, B) > x  # ty: ignore[unsupported-operator]  # noqa: B015


def test_only_tensors_and_numbers() -> None:
    x = Tensor.from_list([1.0, 2.0], f32)

    for other in (np.ones(2), [1, 2], None):
        with pytest.raises(TypeError, match=f"Tensor == {type(other).__name__}"):
            x == other  # noqa: B015
        with pytest.raises(TypeError, match=f"Tensor != {type(other).__name__}"):
            other != x  # noqa: B015
        with pytest.raises(TypeError):
            x < other  # ty: ignore[unsupported-operator]  # noqa: B015
