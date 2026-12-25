import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, Tensor, bf16, bool_, f32, i32, i64
from axon._core.backend import Backend
from axon._core.ops.sum import Sum
from axon._core.shape import Axis, ShapeError

B, K, T = Axis("B", 2), Axis("K", 3), Axis("T", 2)
X = [[1, 2, 3], [4, 5, 6]]


@pytest.mark.parametrize("dtype", [f32, i32])
def test_drops_axis_by_name_or_position(backend: Backend, dtype: type[DType]) -> None:
    x = make(backend, X, dtype, B, K)
    for y in (x.sum(K), x.sum(-1)):
        assert y.to_list() == [6, 15]
        assert repr(y.shape) == "(B=2,)"
        assert y.dtype is backend.dtype_of(y._data) is dtype
    assert x.sum(B).to_list() == [5, 7, 9]


def test_keep(backend: Backend) -> None:
    x = make(backend, X, f32, B, K)
    y = x.sum(K, keep=True)
    assert y.to_list() == [[6], [15]]
    assert repr(y.shape) == "(B=2, 1)"
    assert repr((x + y).shape) == "(B=2, K=3)"


def test_all_axes(backend: Backend) -> None:
    y = make(backend, X, f32, B, K).sum()
    assert y.shape == ()
    assert y.item() == 21
    assert make(backend, 5, f32).sum().item() == 5


def test_same_size_axes_by_name(backend: Backend) -> None:
    x = make(backend, [[1, 2], [3, 4]], f32, B, T)
    assert x.sum(B).to_list() == [4, 6]
    assert x.sum(T).to_list() == [3, 7]


def test_duplicate_name(backend: Backend) -> None:
    x = make(backend, [[1, 2], [3, 4]], f32, B, B)
    with pytest.raises(ShapeError):
        x.sum(B)
    assert x.sum(-1).to_list() == [3, 7]


def test_bf16_does_not_stall(backend: Backend) -> None:
    assert make(backend, [1] * 1000, bf16, 1000).sum().item() == 1000


def test_bool(backend: Backend) -> None:
    y = make(backend, [[True, True, False], [True, True, True]], bool_, B, K).sum(K)
    assert y.dtype is backend.dtype_of(y._data) is i64
    assert y.to_list() == [2, 3]


def test_type_parameter_in_fn(backend: Backend) -> None:
    class RowSum(ax.Fn):
        def forward[B, K](self, x: Tensor[f32, B, K]) -> Tensor[f32, B]:
            return x.sum(K)

    y = RowSum()(make(backend, X, f32, 2, 3))
    assert y.to_list() == [6, 15]


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("axis", [B, -1, None])
def test_backward(axis: int | None, keep: bool) -> None:
    check_backward(lambda: Sum(axis, keep=keep), exact(X, B, K))


def test_backward_keeps_names_and_dtype(backend: Backend) -> None:
    op = Sum(B)
    op.forward(make(backend, X, bf16, B, K))
    (gx,) = op.backward(make(backend, [1, 2, 3], bf16, K))
    assert gx.to_list() == [[1, 2, 3], [1, 2, 3]]
    assert gx.dtype is bf16
    assert repr(gx.shape) == "(B=2, K=3)"
