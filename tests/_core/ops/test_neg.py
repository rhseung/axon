import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, f16, i32
from axon._core.backend import Backend
from axon._core.ops.neg import Neg
from axon._core.shape import Axis

B = Axis("B", 2)


@pytest.mark.parametrize("dtype", [f16, i32])
def test_negates(backend: Backend, dtype: type[DType]) -> None:
    y = -make(backend, [1, -2], dtype, B)  # ty: ignore[unsupported-operator]
    assert y.to_list() == [-1, 2]
    assert y.dtype is backend.dtype_of(y._data) is dtype
    assert repr(y.shape) == "(B=2,)"


def test_mask(backend: Backend) -> None:
    with pytest.raises(TypeError, match=r"-bool: use \.astype\(i64\)"):
        -make(backend, [True, False], ax.bool, B)  # ty: ignore[unsupported-operator]


def test_backward() -> None:
    check_backward(Neg, exact([1, -2], B))
