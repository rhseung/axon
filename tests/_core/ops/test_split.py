import pytest
from helpers import check_backward, exact, make

from axon import bf16
from axon._core.backend import Backend
from axon._core.ops.split import Split
from axon._core.shape import Axis, ShapeError

B, K, M, N = Axis("B", 2), Axis("K", 4), Axis("M", 1), Axis("N", 3)
X = [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_splits(backend: Backend) -> None:
    x = make(backend, X, bf16, B, K)
    a, b = x.split(K, (M, N))

    assert (a.to_list(), b.to_list()) == ([[1], [5]], [[2, 3, 4], [6, 7, 8]])
    assert (repr(a.shape), repr(b.shape)) == ("(B=2, M=1)", "(B=2, N=3)")
    assert a.dtype is backend.dtype_of(a._data) is bf16
    assert [y.to_list() for y in x.split(0, (1, 1))] == [[X[0]], [X[1]]]


@pytest.mark.parametrize("sizes", [(2, 3), (5, -1), ()])
def test_sizes(backend: Backend, sizes: tuple[int, ...]) -> None:
    with pytest.raises(ShapeError, match=r"cannot split \(B=2, K=4\): .* != K=4"):
        make(backend, X, bf16, B, K).split(K, sizes)


def test_backward() -> None:
    check_backward(lambda: Split(K, (M, N)), exact(X, B, K))
    check_backward(lambda: Split(K, (1, 1, 2)), exact(X, B, K))
