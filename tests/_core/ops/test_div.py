import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, Tensor, bf16, f16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.div import Div
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)


def test_divides_by_axis_name(backend: Backend) -> None:
    x = make(backend, [[2, 4, 6], [8, 10, 12]], f32, B, K)
    b = make(backend, [2, 4, 8], f32, K)

    assert (x / b).to_list() == [[1, 1, 0.75], [4, 2.5, 1.5]]
    assert repr((b / x).shape) == "(B=2, K=3)"
    assert (x / 2).to_list() == [[1, 2, 3], [4, 5, 6]]
    assert (8 / b).to_list() == [4, 2, 1]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (f16, f16, f16),
        (f16, bf16, f32),
        (ax.bool, f16, f16),
        (i32, i64, f32),
        (i64, i64, f32),
        (ax.bool, i64, f32),
        (ax.bool, ax.bool, f32),
    ],
)
def test_dtype(backend: Backend, a: type[DType], b: type[DType], expected: type[DType]) -> None:
    y = make(backend, [1, 0], a, B) / make(backend, [1, 1], b, B)  # ty: ignore[unsupported-operator]
    assert y.dtype is backend.dtype_of(y._data) is expected
    assert y.to_list() == [1, 0]


def test_integers(backend: Backend) -> None:
    i = make(backend, [1, 3], i64, B)
    assert (i / 2).to_list() == [0.5, 1.5]
    assert (3 / i).to_list() == [3, 1]
    with pytest.raises(TypeError, match=r"astype\(f32\)"):
        i / 2.5  # ty: ignore[unsupported-operator]


def test_no_in_place_div() -> None:
    x = Tensor.from_list([1.0], f32)
    with pytest.raises(TypeError, match="immutable"):
        x /= 2  # ty: ignore[unsupported-operator]


def test_backward() -> None:
    a = exact([[1, 2, 3], [4, 5, 6]], B, K)
    b = exact([1, -1, 2], K)
    check_backward(Div, a, b)
    check_backward(Div, b, a)
