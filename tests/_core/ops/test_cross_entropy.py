import math

import numpy as np
import pytest
from helpers import check_backward, exact, make

from axon import DType, Tensor, bf16, f16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.cross_entropy import CrossEntropy
from axon._core.shape import Axis, ShapeError

B, K = Axis("B", 2), Axis("K", 3)
Z = [[1, 2, 3], [3, 0, 1]]


@pytest.mark.parametrize(("dtype", "error"), [(f32, 1e-6), (f16, 1e-3), (bf16, 1e-2)])
@pytest.mark.parametrize("label", [i32, i64])
def test_matches_the_formula(
    backend: Backend, dtype: type[DType], error: float, label: type[DType]
) -> None:
    t = make(backend, [2, 1], label, B)
    y = CrossEntropy().forward(make(backend, Z, dtype, B, K), t)  # ty: ignore[invalid-argument-type]
    z = np.array(Z, np.float64)
    expected = (np.log(np.exp(z).sum(1)) - z[[0, 1], [2, 1]]).mean()

    assert y.dtype is backend.dtype_of(y._data) is dtype
    assert y.shape == ()
    assert math.isclose(y.item(), expected, rel_tol=error)


def test_large_logits(backend: Backend) -> None:
    z = make(backend, [[1000, 0, float("-inf")]], f32, 1, K)
    assert CrossEntropy().forward(z, make(backend, [0], i64, 1)).item() == 0
    assert CrossEntropy().forward(z, make(backend, [1], i64, 1)).item() == 1000


def test_large_batch_in_f16(backend: Backend) -> None:
    op = CrossEntropy()
    z, t = make(backend, [[0, 20]] * 5000, f16, 5000, 2), make(backend, [0] * 5000, i64, 5000)
    assert op.forward(z, t).item() == 20
    gz, _ = op.backward(make(backend, 1, f16))
    assert gz.dtype is f16


def test_label_out_of_range(backend: Backend) -> None:
    for label in (3, -1):
        t = make(backend, [0, label], i64, B)
        assert CrossEntropy().forward(make(backend, Z, f32, B, K), t).item() == float("inf")


def test_errors(backend: Backend) -> None:
    z, t = make(backend, Z, f32, B, K), make(backend, [2, 1], i64, B)

    with pytest.raises(ShapeError, match=r"\(B=2, K=3\), \(K=3,\), expected \(B, K\), \(B,\)"):
        CrossEntropy().forward(z, make(backend, [0, 1, 2], i64, K))
    with pytest.raises(TypeError, match="labels f32"):
        CrossEntropy().forward(z, z.max(K))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="cross_entropy of i64"):
        CrossEntropy().forward(z.astype(i64), t)


def test_backward() -> None:
    t = Tensor.from_list([2, 1], i64)
    check_backward(CrossEntropy, exact(Z, 2, K), t)
