from collections.abc import Callable

import numpy as np
import pytest
from helpers import check_backward, exact, make

from axon import DType, bf16, f16, f32, i64
from axon._core.backend import Backend
from axon._core.ops.exp import Exp
from axon._core.ops.log import Log
from axon._core.ops.sqrt import Sqrt
from axon._core.ops.tanh import Tanh
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 2)
X = [[0.5, 1], [2, 4]]


@pytest.mark.parametrize("name", ["exp", "log", "sqrt", "tanh"])
@pytest.mark.parametrize(("dtype", "error"), [(f32, 1e-6), (f16, 1e-3), (bf16, 1e-2)])
def test_matches_numpy(backend: Backend, name: str, dtype: type[DType], error: float) -> None:
    y = getattr(make(backend, X, dtype, B, K), name)()
    assert y.dtype is backend.dtype_of(y._data) is dtype
    assert repr(y.shape) == "(B=2, K=2)"
    expected = getattr(np, name)(np.array(X))
    np.testing.assert_allclose(np.array(y.to_list()), expected, rtol=error, atol=error)


@pytest.mark.parametrize("name", ["exp", "log", "sqrt", "tanh"])
def test_integers(backend: Backend, name: str) -> None:
    with pytest.raises(TypeError, match=rf"{name} of i64: use \.astype\(f32\)"):
        getattr(make(backend, X, i64, B, K), name)()


@pytest.mark.parametrize("op", [Exp, Log, Sqrt, Tanh])
def test_backward(op: Callable[[], object]) -> None:
    check_backward(op, exact(X, B, K))
