import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import Tensor, bf16, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.scatter_add import ScatterAdd
from axon._core.ops.take import Take
from axon._core.shape import Axis

V, C, B, T = Axis("V", 3), Axis("C", 2), Axis("B", 2), Axis("T", 2)
W = [[1, 2], [3, 4], [5, 6]]


def test_embedding(backend: Backend) -> None:
    class Embedding[V, C](ax.Fn):
        W: Tensor[f32, V, C]

        def forward[B, T](self, idx: Tensor[i64, B, T]) -> Tensor[f32, B, T, C]:
            return self.W.take(idx, V)

    model = Embedding[3, 2]()
    model.W = make(backend, W, f32, V, C)
    y = model(make(backend, [[2, 0], [2, 2]], i64, 2, 2))
    assert y.to_list() == [[[5, 6], [1, 2]], [[5, 6], [5, 6]]]
    assert repr(y.shape) == "(B=2, T=2, C=2)"


def test_other_axis(backend: Backend) -> None:
    x = make(backend, W, bf16, V, C)
    y = x.take(make(backend, [1], i32, 1), C)
    assert y.dtype is backend.dtype_of(y._data) is bf16
    assert y.to_list() == [[2], [4], [6]]
    assert x.take(make(backend, 1, i64), V).to_list() == [3, 4]


def test_index_dtype(backend: Backend) -> None:
    x = make(backend, W, f32, V, C)
    with pytest.raises(TypeError, match="idx f32, expected i32 or i64"):
        x.take(x, V)  # ty: ignore[invalid-argument-type]


def test_scatter_add(backend: Backend) -> None:
    x, idx = make(backend, W, f32, 3, C), make(backend, [0, 2, 0], i64, 3)
    y = ScatterAdd(0, V).forward(x, idx)
    assert y.to_list() == [[6, 8], [0, 0], [3, 4]]
    assert repr(y.shape) == "(V=3, C=2)"


def test_scatter_add_does_not_stall(backend: Backend) -> None:
    ones, idx = make(backend, [1] * 1000, bf16, 1000), make(backend, [0] * 1000, i64, 1000)
    y = ScatterAdd(0, 1).forward(ones, idx)
    assert y.dtype is backend.dtype_of(y._data) is bf16
    assert y.to_list() == [1000]


@pytest.mark.parametrize("axis", [V, C])
def test_backward(axis: Axis) -> None:
    idx = Tensor.from_list([[1, 0], [1, 1]], i64)
    check_backward(lambda: Take(axis), exact(W, V, C), idx)


def test_scatter_add_backward() -> None:
    idx = Tensor.from_list([1, 0, 1], i64)
    check_backward(lambda: ScatterAdd(0, 4), exact(W, 3, C), idx)
    check_backward(lambda: ScatterAdd(1, 4), exact([[1, 2, 3], [4, 5, 6]], C, 3), idx)
