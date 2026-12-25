import numpy as np
import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, Tensor, bf16, f16, f32, i64
from axon._core.backend import Backend
from axon._core.ops.matmul import MatMul
from axon._core.shape import Axis, ShapeError

A, B, K, M, N = Axis("A", 2), Axis("B", 3), Axis("K", 2), Axis("M", 2), Axis("N", 3)
X, W = [[1, 2], [3, 4]], [[1, 0, 1], [0, 1, 1]]


@pytest.mark.parametrize(
    ("a", "b", "expected"), [(f32, f32, f32), (bf16, bf16, bf16), (f16, bf16, f32)]
)
def test_multiplies(
    backend: Backend, a: type[DType], b: type[DType], expected: type[DType]
) -> None:
    y = make(backend, X, a, M, K) @ make(backend, W, b, K, N)  # ty: ignore[unsupported-operator]
    assert y.to_list() == [[1, 2, 3], [3, 4, 7]]
    assert y.dtype is backend.dtype_of(y._data) is expected
    assert repr(y.shape) == "(M=2, N=3)"


def test_batch_axes_broadcast(backend: Backend) -> None:
    x = make(backend, np.arange(24).reshape(2, 3, 2, 2).tolist(), f32, A, B, M, K)
    w = make(backend, W, f32, K, N)
    k = make(backend, np.arange(18).reshape(3, 2, 3).tolist(), f32, B, K, N)

    for y, other in ((x @ w, w), (x @ k, k)):
        assert repr(y.shape) == "(A=2, B=3, M=2, N=3)"
        np.testing.assert_array_equal(y.to_numpy(), x.to_numpy() @ other.to_numpy())


def test_affine(backend: Backend) -> None:
    class Affine(ax.Fn):
        def forward[B, I, O](
            self, x: Tensor[f32, B, I], w: Tensor[f32, I, O], b: Tensor[f32, O]
        ) -> Tensor[f32, B, O]:
            return x @ w + b

    x, w, b = (
        make(backend, X, f32, 2, 2),
        make(backend, W, f32, 2, 3),
        make(backend, [1, 1, 1], f32, 3),
    )
    y = Affine()(x, w, b)

    assert y.to_list() == [[2, 3, 4], [4, 5, 8]]
    assert repr(y.shape) == "(B=2, O=3)"


def test_errors(backend: Backend) -> None:
    x = make(backend, X, f32, M, K)

    with pytest.raises(ShapeError, match=r"\(M=2, K=2\) @ \(M=2, K=2\): K=2 != M=2"):  # same size
        x @ x
    with pytest.raises(ShapeError, match="expected 2 or more axes"):
        x @ make(backend, [1, 2], f32, K)
    with pytest.raises(TypeError, match=r"@ of i64: use \.astype\(f32\)"):
        i = make(backend, X, i64, K, K)
        i @ i  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        x @ 2  # ty: ignore[unsupported-operator]


def test_backward() -> None:
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(3, 2, 2)).tolist(), rng.normal(size=(2, 3)).tolist()
    check_backward(MatMul, exact(x, B, M, K), exact(w, K, N))
    check_backward(MatMul, exact(w, K, N), exact(rng.normal(size=(2, 3, 2)).tolist(), A, N, M))
