import pytest
from helpers import check_backward, exact, make

from axon import f32
from axon._core.backend import Backend
from axon._core.ops.transpose import Transpose
from axon._core.shape import Axis, ShapeError

A, B, K = Axis("A", 1), Axis("B", 2), Axis("K", 3)
X = [[[1, 2, 3], [4, 5, 6]]]


def test_swaps_by_name_or_position(backend: Backend) -> None:
    x = make(backend, X, f32, A, B, K)
    for y in (x.transpose(B, K), x.transpose(K, B), x.transpose(-1, -2)):
        assert y.to_list() == [[[1, 4], [2, 5], [3, 6]]]
        assert repr(y.shape) == "(A=1, K=3, B=2)"
    assert repr(x.transpose(A, K).shape) == "(K=3, B=2, A=1)"


def test_duplicate_name(backend: Backend) -> None:
    x = make(backend, [[1, 2], [3, 4]], f32, B, B)
    with pytest.raises(ShapeError, match="ambiguous"):
        x.transpose(B, B)
    assert x.transpose(0, 1).to_list() == [[1, 3], [2, 4]]


def test_backward() -> None:
    check_backward(lambda: Transpose(A, K), exact(X, A, B, K))
