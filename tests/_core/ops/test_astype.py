import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, f16, f32, f64, i32, i64
from axon._core.backend import Backend
from axon._core.ops.astype import AsType
from axon._core.shape import Axis

B = Axis("B", 3)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [(f32, [-1.5, 0, 2.5]), (i64, [-1, 0, 2]), (ax.bool, [True, False, True])],
)
def test_converts(backend: Backend, dtype: type[DType], expected: list[float]) -> None:
    y = make(backend, [-1.5, 0, 2.5], f16, B).astype(dtype)
    assert y.dtype is backend.dtype_of(y._data) is dtype
    assert y.to_list() == expected
    assert repr(y.shape) == "(B=3,)"


def test_lets_integers_meet_floats(backend: Backend) -> None:
    i = make(backend, [1, 2, 3], i32, B)
    assert (i.astype(f32) + make(backend, [0.5, 0.5, 0.5], f32, B)).to_list() == [1.5, 2.5, 3.5]


def test_backward(backend: Backend) -> None:
    check_backward(lambda: AsType(f64), exact([1, 2, 3], B))
    op = AsType(f32)
    op.forward(make(backend, [1, 2, 3], f16, B))
    (gx,) = op.backward(make(backend, [1, 2, 3], f32, B))
    assert gx.dtype is f16
