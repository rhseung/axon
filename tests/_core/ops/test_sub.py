import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, Tensor, f16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.sub import Sub
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)


def test_subtracts_by_axis_name(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3], [4, 5, 6]], f32, B, K)
    b = make(backend, [1, 1, 2], f32, K)
    assert (x - b).to_list() == [[0, 1, 1], [3, 4, 4]]
    assert (b - x).to_list() == [[0, -1, -1], [-3, -4, -4]]
    assert repr((b - x).shape) == "(B=2, K=3)"


@pytest.mark.parametrize(("dtype", "expected"), [(f16, f16), (i32, i32), (ax.bool, i64)])
def test_python_number(backend: Backend, dtype: type[DType], expected: type[DType]) -> None:
    x = make(backend, [0, 1], dtype, B)
    for y, values in ((x - 1, [-1, 0]), (1 - x, [1, 0])):  # ty: ignore[unsupported-operator]
        assert y.dtype is backend.dtype_of(y._data) is expected
        assert y.to_list() == values


def test_masks(backend: Backend) -> None:
    m = make(backend, [True, False], ax.bool, B)
    with pytest.raises(TypeError, match=r"bool - bool: use != or \.astype\(i64\)"):
        m - m  # ty: ignore[unsupported-operator]
    assert (make(backend, [3, 3], f32, B) - m).to_list() == [2, 3]


def test_no_in_place_sub() -> None:
    x = Tensor.from_list([1.0], f32)
    with pytest.raises(TypeError, match="immutable"):
        x -= 1  # ty: ignore[unsupported-operator]


def test_backward() -> None:
    a = exact([[1, 2, 3], [4, 5, 6]], B, K)
    b = exact([1, -1, 2], K)
    check_backward(Sub, a, b)
    check_backward(Sub, b, a)
