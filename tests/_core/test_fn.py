import numpy as np
import pytest

import axon as ax
from axon import DType, Shape, Tensor, f32, i64
from axon._core.shape import Axis, ShapeError


def zeros[*S](*shape: int) -> Tensor[f32, *S]:
    return zeros_of(f32, *shape)


def zeros_of[D: DType, *S](dtype: type[D], *shape: int) -> Tensor[D, *S]:
    return Tensor.from_numpy(np.zeros(shape, dtype=np.bool_), dtype)._renamed(Shape(shape))


# the caller's axes, named unlike those in the Fns
N = Axis("N", 8)
F = Axis("F", 784)


class Same[D](ax.Fn):
    def forward[B](self, x: Tensor[f32, B, D]) -> Tensor[f32, B, D]:
        self.seen = x.shape
        return x


class Pointwise(ax.Fn):
    def forward[*S](self, x: Tensor[f32, *S], y: Tensor[f32, *S]) -> Tensor[f32, *S]:
        self.seen = Shape(S), y.shape
        return x


class Heads[C, N, K = C // N](ax.Fn):
    def __init__(self, *, layers: int = 1) -> None:
        self.sizes = (C, N, K)
        self.layers = layers


# Sizes


def test_sizes_make_a_subclass() -> None:
    sized = Same[784]
    assert sized.__name__ == "Same[D=784]"
    assert issubclass(sized, Same)
    assert Same[784] is sized
    assert Same[785] is not sized


def test_caller_axis_keeps_its_name() -> None:
    assert Same[Axis("C", 784)].__name__ == "Same[C=784]"
    assert Same[Axis("C", 784)] is not Same[784]  # same size, other name


def test_derived_axis() -> None:
    model = Heads[768, 12](layers=3)
    assert repr(model.sizes) == "(C=768, N=12, K=64)"
    assert model.layers == 3
    assert Heads[768, 12, 32].__name__ == "Heads[C=768, N=12, K=32]"


def test_derived_axis_must_divide() -> None:
    class Scaled[C, F = 2 * C // 3](ax.Fn): ...

    assert Scaled[6].__name__ == "Scaled[C=6, F=4]"
    with pytest.raises(ShapeError, match=r"F: 8 % 3 != 0 \(C=4\)"):
        Scaled[4]
    with pytest.raises(ShapeError, match=r"K: 768 % 10 != 0 \(C=768, N=10\)"):
        Heads[768, 10]


def test_wrong_sizes() -> None:
    with pytest.raises(ShapeError, match=r"Heads\[C, N, K\]: missing N"):
        Heads[768]  # ty: ignore[invalid-type-arguments]
    with pytest.raises(ShapeError, match=r"Same\[D\]: 2 sizes, expected 1"):
        Same[1, 2]  # ty: ignore[invalid-type-arguments]
    with pytest.raises(TypeError, match="'784', expected int or dtype"):
        Same["784"]
    with pytest.raises(ShapeError, match=r"Heads\[C, N, K\]"):
        Heads()


def test_axes_pass_down_and_through_inheritance() -> None:
    class Outer[C, F = 4 * C](ax.Fn):
        def __init__(self) -> None:
            self.inner = Same[F]()

    class Wide[C](Same[C]):
        def __init__(self) -> None:
            super().__init__()
            self.size = C

    class Fixed(Same[8]): ...

    assert type(Outer[8]().inner).__name__ == "Same[F=32]"
    for model in (Wide[8](), Fixed()):
        assert isinstance(model, Same)
        model(zeros(2, 8))
        assert repr(model.seen)[:4] == "(B=2"
        with pytest.raises(ShapeError):
            model(zeros(2, 9))


# Calls


def test_unnamed_input_gets_names() -> None:
    model = Same[784]()
    x = zeros(32, 784)
    y = model(x)
    assert repr(model.seen) == repr(y.shape) == "(B=32, D=784)"
    assert repr(x.shape) == "(32, 784)"  # unchanged
    assert repr(model(x=x).shape) == "(B=32, D=784)"


def test_named_input_keeps_the_callers_name() -> None:
    model = Same[784]()
    assert repr(model(zeros(N, Axis("D", 784))).shape) == "(N=8, D=784)"


def test_same_size_with_another_name() -> None:
    with pytest.raises(ShapeError, match=r"x \(32, F=784\), expected \(B, D=784\)"):
        Same[784]()(zeros(32, F))


def test_wrong_input() -> None:
    model = Same[784]()
    with pytest.raises(ShapeError) as error:
        model(zeros(32, 100))
    assert str(error.value) == "Same[D=784]: x (32, 100), expected (B, D=784)"
    with pytest.raises(ShapeError, match=r"x \(784,\), expected \(B, D=784\)"):
        model(zeros(784))
    with pytest.raises(TypeError, match="x i64, expected f32"):
        model(zeros_of(i64, 32, 784))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="x ndarray, expected Tensor"):
        model(np.zeros((32, 784)))  # ty: ignore[invalid-argument-type]


def test_wrong_output() -> None:
    class Bad[D](ax.Fn):
        def forward[B](self, x: Tensor[f32, B, D]) -> Tensor[f32, B, D]:
            return zeros(int(x.shape[0]), 3)

    with pytest.raises(ShapeError, match=r"return \(2, 3\), expected \(B=2, D=4\)"):
        Bad[4]()(zeros(2, 4))


def test_axis_must_agree_between_inputs() -> None:
    class Pair(ax.Fn):
        def forward[B, K](self, z: Tensor[f32, B, K], y: Tensor[i64, B]) -> Tensor[i64, B]:
            return y

    assert repr(Pair()(zeros(N, 10), zeros_of(i64, 8)).shape) == "(N=8,)"
    with pytest.raises(ShapeError, match=r"y \(9,\), expected \(N=8,\)"):
        Pair()(zeros(N, 10), zeros_of(i64, 9))


def test_name_does_not_depend_on_argument_order() -> None:
    class Pair(ax.Fn):
        def forward[B](self, x: Tensor[f32, B], y: Tensor[f32, B]) -> Tensor[f32, B]:
            return x

    assert repr(Pair()(zeros(8), zeros(N)).shape) == "(N=8,)"
    assert repr(Pair()(zeros(N), zeros(8)).shape) == "(N=8,)"


def test_default_makes_another_axis_of_the_same_size() -> None:
    class Attention(ax.Fn):
        def forward[B, T, S = T](self, x: Tensor[f32, B, T]) -> Tensor[f32, B, S]:
            self.seen = (B, T, S)
            return zeros(B, S)  # ty: ignore[invalid-argument-type]

    model = Attention()
    assert repr(model(zeros(8, 8)).shape) == "(B=8, S=8)"
    assert repr(model.seen) == "(B=8, T=8, S=8)"
    model(zeros(2, 5))  # sizes of the last call are gone
    assert repr(model.seen) == "(B=2, T=5, S=5)"


def test_floor_division_in_the_body() -> None:
    class Half(ax.Fn):
        def forward[T](self, x: Tensor[f32, T]) -> Tensor[f32, T]:
            self.half = T // 2
            return x

    model = Half()
    model(zeros(5))
    assert model.half == 2


def test_star_takes_any_axes() -> None:
    model = Pointwise()
    y = model(zeros(N, 3), zeros(8, 3))
    assert repr(y.shape) == "(N=8, 3)"  # *S gives no names
    assert repr(model.seen) == "((N=8, 3), (N=8, 3))"
    assert repr(model(zeros(), zeros()).shape) == "()"
    for wrong in [(3, 2), (2,), (2, 3, 1)]:
        with pytest.raises(ShapeError):
            model(zeros(2, 3), zeros(*wrong))


def test_star_between_axes() -> None:
    class Last[C](ax.Fn):
        def forward[B, *S](self, x: Tensor[f32, B, *S, C]) -> Tensor[f32, B, *S, C]:
            return x

    assert repr(Last[4]()(zeros(2, 3, 5, 4)).shape) == "(B=2, 3, 5, C=4)"
    assert repr(Last[4]()(zeros(2, 4)).shape) == "(B=2, C=4)"
    with pytest.raises(ShapeError, match=r"x \(4,\), expected \(B, \*S, C=4\)"):
        Last[4]()(zeros(4))


def test_dtype_parameter() -> None:
    class AnyType(ax.Fn):
        def forward[D: DType, B](self, x: Tensor[D, B], y: Tensor[D, B]) -> Tensor[D, B]:
            return x

    assert AnyType()(zeros_of(i64, 2), zeros_of(i64, 2)).dtype is i64
    with pytest.raises(TypeError, match="y f32, expected i64"):
        AnyType()(zeros_of(i64, 2), zeros(2))  # ty: ignore[invalid-argument-type]


def test_axis_math_does_not_go_in_hints() -> None:
    class Bad(ax.Fn):
        def forward[T](self, x: Tensor[f32, 2 * T]) -> None: ...  # ty: ignore[unsupported-operator]

    with pytest.raises(ShapeError, match="no axis math in hints"):
        Bad()(zeros(4))


class Sigmoid(ax.Fn):
    def forward[F: ax.Float, *S](self, x: Tensor[F, *S]) -> Tensor[F, *S]:
        return 1 / (1 + (-x).exp())


class Odd(ax.Fn):
    def forward[I: ax.Int, *S](self, x: Tensor[I, *S]) -> Tensor[I, *S]:
        return x * 2 + 1


@pytest.mark.parametrize("dtype", [ax.f16, ax.bf16, ax.f32])
def test_float_parameter(dtype: type[ax.Float]) -> None:
    y = Sigmoid()(zeros_of(dtype, 2))
    assert y.dtype is dtype
    assert y.to_numpy().tolist() == [0.5, 0.5]


@pytest.mark.parametrize("dtype", [ax.i32, ax.i64])
def test_int_parameter(dtype: type[ax.Int]) -> None:
    y = Odd()(zeros_of(dtype, 2))
    assert y.dtype is dtype
    assert y.to_numpy().tolist() == [1, 1]


class Not(ax.Fn):
    def forward[M: ax.Bool, *S](self, x: Tensor[M, *S]) -> Tensor[ax.bool_, *S]:
        return x == False  # noqa: E712


def test_bool_parameter() -> None:
    y = Not()(zeros_of(ax.bool_, 2))
    assert y.dtype is ax.bool_
    assert y.to_numpy().tolist() == [True, True]
