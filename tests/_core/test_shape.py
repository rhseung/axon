"""축을 크기가 아니라 이름으로 구분하는지, 출력에 이름과 크기가 다 나오는지 봐요."""

import copy
import pickle

import numpy as np
import pytest

from axon import Shape
from axon._core.backend import Backend
from axon._core.shape import Axis, ShapeError

# 크기가 모두 같아서 이름을 안 보면 바로 틀려요
B, N, T = Axis("B", 8), Axis("N", 8), Axis("T", 8)
D = Axis("D", 784)


def test_axis_prints_name_and_size() -> None:
    assert repr(D) == str(D) == f"{D}" == "D=784"


def test_axis_calculates_as_int() -> None:
    assert D // 2 == 392
    assert type(4 * D) is int
    assert Axis("K", 64) ** 0.5 == 8.0


def test_axis_equality_sees_the_name() -> None:
    assert B == Axis("B", 8)
    assert B != T
    assert not B == T
    assert B != Axis("B", 16)


def test_axis_equals_a_plain_number_by_size() -> None:
    assert B == 8
    assert 8 == B
    assert not B != 8
    assert B != 9
    assert hash(B) == hash(8)


def test_shape_equality() -> None:
    assert Shape((B, D)) == (8, 784)
    assert Shape((B, D)) == Shape((B, D))
    assert Shape((B, D)) != Shape((T, D))


@pytest.mark.parametrize("clone", [copy.deepcopy, lambda a: pickle.loads(pickle.dumps(a))])
def test_axis_copy_keeps_name(clone) -> None:
    assert repr(clone(D)) == "D=784"


def test_shape_prints_names() -> None:
    assert repr(Shape((B, D))) == "(B=8, D=784)"
    assert repr(Shape((32, 784))) == "(32, 784)"
    assert repr(Shape((B, 784))) == "(B=8, 784)"
    assert repr(Shape()) == "()"


def test_shape_is_a_tuple_of_ints() -> None:
    shape = Shape((B, D))
    assert shape == (8, 784)
    assert shape.size == 8 * 784
    assert Shape().size == 1  # 0차원 텐서도 원소는 하나예요


def test_pick_axis_by_name() -> None:
    shape = Shape((B, N, T, D))
    assert [shape.position(a) for a in (B, N, T, D)] == [0, 1, 2, 3]
    assert repr(shape[T]) == "T=8"


def test_pick_axis_by_position() -> None:
    shape = Shape((B, T, D))
    assert shape.position(0) == 0
    assert shape.position(-1) == 2
    assert repr(shape[-1]) == "D=784"
    assert repr(shape[1:]) == "(T=8, D=784)"
    assert isinstance(shape[1:], Shape)


def test_repeated_name_needs_a_position() -> None:
    weight = Shape((D, D))
    with pytest.raises(ShapeError, match=r"D 축이 2번.*S = T"):
        weight.position(D)
    assert weight.position(-1) == 1


def test_missing_axis() -> None:
    with pytest.raises(ShapeError, match="N 축이 없어요"):
        Shape((B, T)).position(N)
    with pytest.raises(ShapeError, match="N 축이 없어요"):
        Shape((8, 8)).position(N)  # 이름 없는 축은 크기가 같아도 고르지 않아요
    with pytest.raises(ShapeError, match="2 번째"):
        Shape((B, T)).position(2)


def test_same_name_with_another_size() -> None:
    with pytest.raises(ShapeError, match=r"\(B=8, T=8\) / T=16"):
        Shape((B, T)).position(Axis("T", 16))


def test_backend_accepts_named_shape(backend: Backend) -> None:
    x = backend.from_numpy(np.arange(6), "i64")
    y = backend.xp.reshape(x, Shape((Axis("R", 2), Axis("C", 3))))
    assert y.shape == (2, 3)
