import pytest
from helpers import make

from axon import DType, bf16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)


@pytest.mark.parametrize("dtype", [f32, bf16, i32])
def test_argmax(backend: Backend, dtype: type[DType]) -> None:
    x = make(backend, [[1, 5, 5], [6, 4, 2]], dtype, B, K)
    y = x.argmax(K)

    assert y.to_list() == [1, 0]  # the first of equals
    assert y.dtype is backend.dtype_of(y._data) is i64
    assert repr(y.shape) == "(B=2,)"
    assert x.argmax(0, keep=True).to_list() == [[1, 0, 0]]


def test_accuracy(backend: Backend) -> None:
    logits = make(backend, [[1, 5, 3], [6, 4, 2]], f32, B, K)
    labels = make(backend, [1, 2], i64, B)
    assert (logits.argmax(K) == labels).mean().item() == 0.5
