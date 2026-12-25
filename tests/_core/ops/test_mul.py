import numpy as np
import pytest

from axon import DType, Shape, Tensor, bool_, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.mul import Mul
from axon._core.shape import Axis
from axon._core.tensor import Values

B, K = Axis("B", 2), Axis("K", 3)


def make[D: DType, *S](
    backend: Backend, values: Values | float, dtype: type[D], *shape: int
) -> Tensor[D, *S]:
    return Tensor(backend.from_numpy(np.array(values), dtype), dtype, Shape(shape))


def test_multiplies_by_axis_name(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3], [4, 5, 6]], f32, B, K)
    w = make(backend, [10, 0, -1], f32, K)
    for y in (x * w, w * x):
        assert y.to_list() == [[10, 0, -3], [40, 0, -6]]
        assert repr(y.shape) == "(B=2, K=3)"
    assert (x * 2).to_list() == (2 * x).to_list() == [[2, 4, 6], [8, 10, 12]]


@pytest.mark.parametrize(
    ("a", "b", "expected"), [(bool_, f32, f32), (bool_, bool_, bool_), (i32, i64, i64)]
)
def test_dtype(backend: Backend, a: type[DType], b: type[DType], expected: type[DType]) -> None:
    y = make(backend, [1, 0], a, B) * make(backend, [1, 1], b, B)
    assert y.dtype is backend.dtype_of(y._data) is expected
    assert y.to_list() == [1, 0]


def test_no_in_place_mul() -> None:
    x = Tensor.from_list([1.0], f32)
    with pytest.raises(TypeError, match="immutable"):
        x *= 2  # ty: ignore[unsupported-operator]


def test_backward(backend: Backend) -> None:
    a, b = make(backend, [2, 3], f32, B), make(backend, [5, 7], f32, B)
    op = Mul()
    op.forward(a, b)
    ga, gb = op.backward(make(backend, [1, 10], f32, B))
    assert ga.to_list() == [5, 70]
    assert gb.to_list() == [2, 30]
