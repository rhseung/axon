import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, Tensor, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.mul import Mul
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)


def test_multiplies_by_axis_name(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3], [4, 5, 6]], f32, B, K)
    w = make(backend, [10, 0, -1], f32, K)

    for y in (x * w, w * x):
        assert y.to_list() == [[10, 0, -3], [40, 0, -6]]
        assert repr(y.shape) == "(B=2, K=3)"

    assert (x * 2).to_list() == (2 * x).to_list() == [[2, 4, 6], [8, 10, 12]]


@pytest.mark.parametrize(
    ("a", "b", "expected"), [(ax.bool, f32, f32), (ax.bool, ax.bool, ax.bool), (i32, i64, i64)]
)
def test_dtype(backend: Backend, a: type[DType], b: type[DType], expected: type[DType]) -> None:
    y = make(backend, [1, 0], a, B) * make(backend, [1, 1], b, B)
    assert y.dtype is backend.dtype_of(y._data) is expected
    assert y.to_list() == [1, 0]


def test_no_in_place_mul() -> None:
    x = Tensor.from_list([1.0], f32)
    with pytest.raises(TypeError, match="immutable"):
        x *= 2  # ty: ignore[unsupported-operator]


def test_backward() -> None:
    a = exact([[1, 2, 3], [4, 5, 6]], B, K)
    b = exact([1, -1, 2], K)
    check_backward(Mul, a, b)
    check_backward(Mul, b, a)
