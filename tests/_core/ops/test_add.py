"""`a + b` 의 값, dtype, 축 이름. 이후 연산 테스트의 본보기예요."""

import numpy as np
import pytest

import axon as ax
from axon import DType, Shape, Tensor, bf16, bool_, f16, f32, f64, i32, i64
from axon._core.backend import Backend
from axon._core.ops.add import Add
from axon._core.shape import Axis, ShapeError
from axon._core.tensor import Values

B, T, K = Axis("B", 2), Axis("T", 2), Axis("K", 3)


def make[D: DType, *S](
    backend: Backend, values: Values | float, dtype: type[D], *shape: int
) -> Tensor[D, *S]:
    return Tensor(backend.from_numpy(np.array(values), dtype.name), dtype, Shape(shape))


def test_adds_by_axis_name(backend: Backend) -> None:
    x = make(backend, [[1, 2, 3], [4, 5, 6]], f32, B, K)
    b = make(backend, [10, 20, 30], f32, K)
    for y in (x + b, b + x):
        assert y.to_list() == [[11, 22, 33], [14, 25, 36]]
        assert y.dtype is f32
        assert repr(y.shape) == "(B=2, K=3)"
    assert x.to_list() == [[1, 2, 3], [4, 5, 6]]


def test_inside_fn(backend: Backend) -> None:
    class Shift[K](ax.Fn):
        b: Tensor[f32, K]

        def forward[B](self, x: Tensor[f32, B, K]) -> Tensor[f32, B, K]:
            return x + self.b  # ty 도 (B, K) + (K,) 를 (B, K) 로 읽어요

    model = Shift[3]()
    model.b = make(backend, [10, 20, 30], f32, 3)  # 이름 없는 상수도 바로 더할 수 있어요
    y = model(make(backend, [[1, 2, 3], [4, 5, 6]], f32, 2, 3))
    assert y.to_list() == [[11, 22, 33], [14, 25, 36]]
    assert repr(y.shape) == "(B=2, K=3)"


def test_same_size_with_another_name(backend: Backend) -> None:
    with pytest.raises(ShapeError, match="B=2 / T=2"):
        make(backend, [1, 2], f32, B) + make(backend, [1, 2], f32, T)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (f32, f32, f32),
        (f16, bf16, f32),
        (i32, i64, i64),
        (bool_, bf16, bf16),
        (bool_, i32, i32),
        (bool_, bool_, bool_),
    ],
)
def test_dtype(backend: Backend, a: type[DType], b: type[DType], expected: type[DType]) -> None:
    for y in (
        make(backend, [1, 0], a, B) + make(backend, [1, 1], b, B),
        make(backend, [1, 0], b, B) + make(backend, [1, 1], a, B),
    ):
        assert y.dtype is expected
        assert (
            backend.dtype_name(y._data) == expected.name
        )  # 표시만 바뀌고 값은 옛 dtype 이면 안 돼요
        assert y.to_list() == ([True, True] if expected is bool_ else [2, 1])


def test_adds_after_promotion(backend: Backend) -> None:
    big = 2**31 - 1  # i32 로 먼저 더하면 넘쳐요
    y = make(backend, [big], i32, 1) + make(backend, [1], i64, 1)  # ty: ignore[unsupported-operator]
    assert y.to_list() == [2**31]


def test_integers_and_floats_do_not_mix(backend: Backend) -> None:
    with pytest.raises(TypeError, match=r"astype\(f32\)"):
        make(backend, [1], i64, 1) + make(backend, [1], f32, 1)  # ty: ignore[unsupported-operator]


@pytest.mark.parametrize(
    ("dtype", "number", "expected"),
    [(f32, 1, f32), (bf16, 0.5, bf16), (i32, 1, i32), (bool_, 1, i64), (bool_, 1.5, f32)],
)
def test_python_number(
    backend: Backend, dtype: type[DType], number: float, expected: type[DType]
) -> None:
    x = make(backend, [0, 1], dtype, B)
    for y in (x + number, number + x):
        assert y.dtype is expected
        assert y.to_list() == [number, 1 + number]
        assert repr(y.shape) == "(B=2,)"


def test_python_number_that_does_not_fit(backend: Backend) -> None:
    x = make(backend, [0], i32, 1)
    assert (x + (2**31 - 1)).to_list() == [2**31 - 1]
    assert (x + -(2**31)).to_list() == [-(2**31)]
    for number in (2**31, -(2**31) - 1, 2**80):
        with pytest.raises(OverflowError, match="i32"):
            x + number
    with pytest.raises(TypeError, match=r"astype\(f32\)"):
        x + 1.5


def test_scalars_stay_tensors(backend: Backend) -> None:
    y = make(backend, 1, f32) + make(backend, 2, f32)
    assert repr(y.shape) == "()"
    assert (y + 1).item() == 4


def test_only_tensors_and_numbers() -> None:
    x = Tensor.from_list([1.0, 2.0], f64)
    for other in (np.ones(2), [1, 2], None):
        with pytest.raises(TypeError):  # 문구는 상대 타입마다 달라요
            x + other  # ty: ignore[unsupported-operator]
        with pytest.raises(TypeError):  # 문구는 상대 타입마다 달라요
            other + x  # ty: ignore[unsupported-operator]


def test_no_in_place_add() -> None:
    x = Tensor.from_list([1.0], f32)
    with pytest.raises(TypeError, match="immutable"):
        x += 1  # ty: ignore[unsupported-operator]


def test_backward_passes_the_gradient_to_both(backend: Backend) -> None:
    g = make(backend, [0.5, 2], f32, B)
    ga, gb = Add().backward(g)
    assert ga is g
    assert gb is g
