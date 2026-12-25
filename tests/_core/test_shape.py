"""축을 크기가 아니라 이름으로 구분하는지, 출력에 이름과 크기가 다 나오는지 봐요."""

import copy
import pickle

import numpy as np
import pytest

from axon import Shape, i64
from axon._core.backend import Backend
from axon._core.shape import Axis, ShapeError, broadcast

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
    with pytest.raises(ShapeError, match=r"D is ambiguous in \(D=784, D=784\)"):
        weight.position(D)
    assert weight.position(-1) == 1


def test_missing_axis() -> None:
    with pytest.raises(ShapeError, match=r"N not in \(B=8, T=8\)"):
        Shape((B, T)).position(N)
    with pytest.raises(ShapeError, match=r"N not in \(8, 8\)"):
        Shape((8, 8)).position(N)  # 이름 없는 축은 크기가 같아도 고르지 않아요
    with pytest.raises(ShapeError, match="index 2 out of range"):
        Shape((B, T)).position(2)


def test_same_name_with_another_size() -> None:
    with pytest.raises(ShapeError, match=r"T=16 not in \(B=8, T=8\)"):
        Shape((B, T)).position(Axis("T", 16))


def test_backend_accepts_named_shape(backend: Backend) -> None:
    x = backend.from_numpy(np.arange(6), i64)
    y = backend.xp.reshape(x, Shape((Axis("R", 2), Axis("C", 3))))
    assert y.shape == (2, 3)


K = Axis("K", 10)
T1 = Axis("T", 1)


# 기대값은 문자열이에요. `K == 10` 이라 shape 끼리 비교하면 이름이 빠져도 통과해요
@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((B, K), (B, K), "(B=8, K=10)"),
        ((B, K), (K,), "(B=8, K=10)"),  # 빈 자리
        ((B, K), (), "(B=8, K=10)"),  # 0차원
        ((B, K), (B, 1), "(B=8, K=10)"),  # 이름 없는 1
        ((B, 1), (1, K), "(B=8, K=10)"),  # 양쪽이 한 축씩 늘어나요
        ((B, K), (8, 10), "(B=8, K=10)"),  # 이름을 물려받아요
        ((B, 10), (8, K), "(B=8, K=10)"),
        ((8, 10), (10,), "(8, 10)"),  # 둘 다 이름이 없으면 결과도 없어요
        ((D, D), (D, D), "(D=784, D=784)"),
        ((B, T1), (B, 1), "(B=8, T=1)"),
        ((0,), (1,), "(0,)"),  # 큰 쪽이 아니라 1 이 아닌 쪽
        ((), (), "()"),
    ],
)
def test_broadcast(a: tuple[int, ...], b: tuple[int, ...], expected: str) -> None:
    assert repr(broadcast(Shape(a), Shape(b))) == expected
    assert repr(broadcast(Shape(b), Shape(a))) == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ((B,), (T,)),  # 크기가 같아도 이름이 달라요
        ((B, K), (B,)),  # 왼쪽이 아니라 오른쪽 끝부터 맞춰요
        ((T1,), (T,)),  # 이름 있는 축은 1 이어도 안 늘어나요
        ((T1,), (8,)),
        ((K,), (9,)),
        ((3,), (4,)),
    ],
)
def test_broadcast_mismatch(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    for x, y in [(a, b), (b, a)]:
        with pytest.raises(ShapeError):
            broadcast(Shape(x), Shape(y))


def test_broadcast_error_shows_shapes_and_the_pair() -> None:
    with pytest.raises(ShapeError) as error:
        broadcast(Shape((B, K)), Shape((T, K)), "+")
    assert str(error.value) == "cannot broadcast (B=8, K=10) + (T=8, K=10), axis 0: B=8 != T=8"


def test_broadcast_error_shows_the_missing_axis() -> None:
    with pytest.raises(ShapeError) as error:
        broadcast(Shape((B, T, K)), Shape((B, K)), "+")
    assert str(error.value) == (
        "cannot broadcast (B=8, T=8, K=10) + (B=8, K=10) as (1, B=8, K=10), axis 1: T=8 != B=8"
    )
    assert error.value.__notes__ == [
        "  (B=8, T=8, K=10)\n+ (  1, B=8, K=10)\n          ^ T=8 != B=8"
    ]
