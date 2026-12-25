import numpy as np
import pytest
from helpers import make

from axon import DType, bf16, f16, f32
from axon._core.backend import Backend
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)


@pytest.mark.parametrize(("dtype", "error"), [(f32, 1e-6), (f16, 1e-3), (bf16, 1e-2)])
def test_softmax(backend: Backend, dtype: type[DType], error: float) -> None:
    x = make(backend, [[1, 2, 3], [1, 1, 1]], dtype, B, K)
    e = np.exp([[1, 2, 3], [1, 1, 1]])

    for y in (x.softmax(K), x.softmax(-1)):  # ty: ignore[invalid-argument-type]
        assert y.dtype is backend.dtype_of(y._data) is dtype
        assert repr(y.shape) == "(B=2, K=3)"
        np.testing.assert_allclose(y.to_list(), e / e.sum(1, keepdims=True), rtol=error)


def test_large_values(backend: Backend) -> None:
    x = make(backend, [1000, 1000, float("-inf")], f32, K)
    assert x.softmax(K).to_list() == [0.5, 0.5, 0]
