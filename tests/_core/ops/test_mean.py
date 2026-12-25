import pytest
from helpers import make

import axon as ax
from axon import DType, bf16, f16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 4)


@pytest.mark.parametrize(
    ("dtype", "expected"), [(f32, f32), (f16, f16), (bf16, bf16), (i64, f32), (ax.bool, f32)]
)
def test_mean(backend: Backend, dtype: type[DType], expected: type[DType]) -> None:
    x = make(backend, [[1, 0, 0, 0], [1, 1, 1, 0]], dtype, B, K)
    y = x.mean(K)  # ty: ignore[no-matching-overload]

    assert y.to_list() == [0.25, 0.75]
    assert y.dtype is backend.dtype_of(y._data) is expected
    assert repr(y.shape) == "(B=2,)"
    assert x.mean().item() == 0.5  # ty: ignore[no-matching-overload]
    assert repr(x.mean(K, keep=True).shape) == "(B=2, 1)"  # ty: ignore[no-matching-overload]


def test_sum_does_not_overflow(backend: Backend) -> None:
    assert make(backend, [30000] * 4, f16, K).mean().item() == 30000
    assert make(backend, [2**30] * 4, i32, K).mean().item() == 2**30
