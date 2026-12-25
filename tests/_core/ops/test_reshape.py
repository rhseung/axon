import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, Tensor, f32, i32
from axon._core.backend import Backend
from axon._core.ops.reshape import Reshape
from axon._core.shape import Axis, ShapeError

B, K, N = Axis("B", 2), Axis("K", 6), Axis("N", 3)


def test_reshapes(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3, 4, 5, 6]], i32, 1, K)
    y = x.reshape(B, N)

    assert y.to_list() == [[1, 2, 3], [4, 5, 6]]
    assert repr(y.shape) == "(B=2, N=3)"
    assert y.dtype is i32
    assert repr(y.reshape(N, 2).shape) == "(N=3, 2)"
    assert make(backend, [5], f32, 1).reshape().item() == 5


def test_size(backend: Backend) -> None:
    x = make(backend, [1, 2, 3, 4, 5, 6], f32, K)
    with pytest.raises(ShapeError, match=r"reshape \(K=6,\) -> \(B=2, 4\): 6 != 8"):
        x.reshape(B, 4)
    with pytest.raises(ShapeError, match="6 != -2"):
        x.reshape(B, -1)


def test_heads(backend: Backend) -> None:
    class Heads[C, N, K = C // N](ax.Fn):
        def forward[D: DType, B, T](self, x: Tensor[D, B, T, C]) -> Tensor[D, B, N, T, K]:
            return x.reshape(B, T, N, K).transpose(T, N)

    x = make(backend, [[[1, 2, 3, 4], [5, 6, 7, 8]]], f32, 1, 2, 4)
    y = Heads[4, 2]()(x)
    assert y.to_list() == [[[[1, 2], [5, 6]], [[3, 4], [7, 8]]]]
    assert repr(y.shape) == "(B=1, N=2, T=2, K=2)"


def test_backward() -> None:
    check_backward(lambda: Reshape(N, B), exact([[1, 2, 3], [4, 5, 6]], B, N))
