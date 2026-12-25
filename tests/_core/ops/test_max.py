import pytest
from helpers import check_backward, exact, make

import axon as ax
from axon import DType, bf16, f32, i64
from axon._core.backend import Backend
from axon._core.ops.max import Max
from axon._core.shape import Axis

B, K = Axis("B", 2), Axis("K", 3)
X = [[1, 5, 3], [6, 4, 2]]


@pytest.mark.parametrize("dtype", [f32, bf16, i64])
def test_max(backend: Backend, dtype: type[DType]) -> None:
    x = make(backend, X, dtype, B, K)
    y = x.max(K)

    assert y.to_list() == [5, 6]
    assert y.dtype is backend.dtype_of(y._data) is dtype
    assert repr(y.shape) == "(B=2,)"
    assert x.max(0, keep=True).to_list() == [[6, 5, 3]]
    assert x.max().item() == 6


def test_mask(backend: Backend) -> None:
    y = make(backend, [[False, False], [False, True]], ax.bool, B, 2).max(-1)
    assert y.dtype is ax.bool
    assert y.to_list() == [False, True]


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("axis", [B, -1, None])
def test_backward(axis: int | None, keep: bool) -> None:
    check_backward(lambda: Max(axis, keep=keep), exact(X, B, K))


def test_backward_shares_ties(backend: Backend) -> None:
    op = Max(K)
    op.forward(make(backend, [[1, 2, 2], [3, 3, 3]], f32, B, K))
    (gx,) = op.backward(make(backend, [1, 6], f32, B))
    assert gx.to_list() == [[0, 0.5, 0.5], [2, 2, 2]]
