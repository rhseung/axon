"""Tensor. scripts/gen_prims.py writes the <gen_prims> regions."""

from collections.abc import Sequence
from types import NotImplementedType
from typing import ClassVar, Never, TypeVar, overload

import numpy as np

from axon._core.backend import Array, backend_of, load
from axon._core.dtype import (
    DType,
    f32,
    floating,
    i32,
    i64,
    integer,
    number,
    promote_scalar,
    require_dtype,
)
from axon._core.dtype import bool as bool_
from axon._core.primitive import Primitive
from axon._core.shape import Shape

type Values = Sequence[float | Values]

# <gen_prims: slots>
add = Primitive()
argmax = Primitive()
astype = Primitive()
concat = Primitive()
cross_entropy = Primitive()
detach = Primitive()
div = Primitive()
eq = Primitive()
exp = Primitive()
ge = Primitive()
gt = Primitive()
le = Primitive()
log = Primitive()
lt = Primitive()
matmul = Primitive()
max = Primitive()
mean = Primitive()
mul = Primitive()
ne = Primitive()
neg = Primitive()
pow = Primitive()
reshape = Primitive()
scatter_add = Primitive()
softmax = Primitive()
split = Primitive()
sqrt = Primitive()
sub = Primitive()
sum = Primitive()
take = Primitive()
tanh = Primitive()
transpose = Primitive()
var = Primitive()
where = Primitive()
# </gen_prims: slots>


class Tensor[DT: DType, *S]:
    __slots__ = ("_data", "_dtype", "_shape")

    __hash__: ClassVar[None] = None

    __array_ufunc__ = None  # else np.ones(2) + t is an object array of tensors

    def __init__(self, data: Array, dtype: type[DT], shape: Shape) -> None:
        """For ops. `data` must already have this dtype and shape."""
        self._data = data
        self._dtype = dtype
        self._shape = shape

    @property
    def dtype(self) -> type[DT]:
        return self._dtype

    @property
    def shape(self) -> Shape:
        return self._shape

    @staticmethod
    def from_numpy[D: DType, *A](a: np.ndarray, dtype: type[D]) -> Tensor[D, *A]:
        """Copies. Axes get names when a Fn takes the tensor."""
        require_dtype(dtype)

        whole = np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_
        if not issubclass(dtype, floating) and not whole and a.size:  # np.array([]) is f64
            raise TypeError(
                f"{a.dtype} to {dtype.name} loses values, "
                f"use .astype({dtype.name}) on a float tensor"
            )

        return Tensor(load("numpy").from_numpy(a, dtype), dtype, Shape(a.shape))

    @staticmethod
    def from_list[D: DType, *A](values: Values, dtype: type[D]) -> Tensor[D, *A]:
        return Tensor.from_numpy(np.array(values), dtype)

    def to_numpy(self) -> np.ndarray:
        return backend_of(self._data).to_numpy(self._data)

    def to_list(self) -> Values:
        if not self._shape:
            raise ValueError("to_list: 0-d tensor, use .item()")

        return self.to_numpy().tolist()

    def item(self) -> bool | int | float:
        if self._shape.size != 1:
            raise ValueError(f"item: {self._shape}, expected 1 element")

        return self.to_numpy().item()

    def __bool__(self) -> bool:
        if self._shape.size != 1:
            raise ValueError(f"bool: {self._shape}, expected 1 element")

        return bool(self.item())

    # <gen_prims: operators>
    @overload
    def __add__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __add__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __add__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[D, *S]: ...
    @overload  # (B, K) + (K,)
    def __add__[D: DType, A, *R](
        self: Tensor[D, A, *R], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # (K,) + (B, K)
    def __add__[D: DType, A, *R](
        self: Tensor[D, *R], other: Tensor[D, A, *R] | Tensor[bool_, A, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __add__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, *O]: ...
    @overload
    def __add__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[D, *O]: ...
    def __add__[D: DType, E: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[E, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return add.op()(self, lifted)

    @overload
    def __radd__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __radd__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __radd__[D: DType](self: Tensor[D, *S], other: float, /) -> Tensor[D, *S]: ...
    def __radd__[D: DType](self, other: float, /) -> Tensor[D, *S]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return add.op()(lifted, self)

    def __iadd__(self, other: Never, /) -> Never:  # else Python runs x = x + y
        raise TypeError("Tensor is immutable")

    @overload
    def __truediv__[I: integer | bool_](self: Tensor[I, *S], other: int, /) -> Tensor[f32, *S]: ...
    @overload
    def __truediv__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __truediv__[D: floating](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[D, *S]: ...
    @overload  # (B, K) / (K,)
    def __truediv__[D: floating, A, *R](
        self: Tensor[D, A, *R], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # (K,) / (B, K)
    def __truediv__[D: floating, A, *R](
        self: Tensor[D, *R], other: Tensor[D, A, *R] | Tensor[bool_, A, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __truediv__[D: floating, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, *O]: ...
    @overload
    def __truediv__[D: floating, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[D, *O]: ...
    @overload
    def __truediv__[I: integer | bool_, J: integer | bool_, *R, *O](
        self: Tensor[I, *S], other: Tensor[J, *R], /
    ) -> Tensor[f32, *O]: ...
    def __truediv__[D: DType, E: DType, *R, *O](
        self, other: Tensor[D, *R] | float, /
    ) -> Tensor[E, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return div.op()(self, lifted)

    @overload
    def __rtruediv__[I: integer | bool_](self: Tensor[I, *S], other: int, /) -> Tensor[f32, *S]: ...
    @overload
    def __rtruediv__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __rtruediv__[D: floating](self: Tensor[D, *S], other: float, /) -> Tensor[D, *S]: ...
    def __rtruediv__[D: DType](self, other: float, /) -> Tensor[D, *S]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return div.op()(lifted, self)

    def __itruediv__(self, other: Never, /) -> Never:  # else Python runs x = x / y
        raise TypeError("Tensor is immutable")

    @overload
    def __eq__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __eq__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[bool_, *O]: ...
    @overload
    def __eq__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[bool_, *O]: ...
    def __eq__[D: DType, *R, *O](  # ty: ignore[incompatible-method-override]
        self, other: Tensor[D, *R] | float, /
    ) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            raise TypeError(f"Tensor == {type(other).__name__}")

        return eq.op()(self, lifted)

    @overload
    def __ge__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __ge__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[bool_, *O]: ...
    @overload
    def __ge__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[bool_, *O]: ...
    def __ge__[D: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return ge.op()(self, lifted)

    @overload
    def __gt__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __gt__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[bool_, *O]: ...
    @overload
    def __gt__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[bool_, *O]: ...
    def __gt__[D: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return gt.op()(self, lifted)

    @overload
    def __le__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __le__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[bool_, *O]: ...
    @overload
    def __le__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[bool_, *O]: ...
    def __le__[D: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return le.op()(self, lifted)

    @overload
    def __lt__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __lt__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[bool_, *O]: ...
    @overload
    def __lt__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[bool_, *O]: ...
    def __lt__[D: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return lt.op()(self, lifted)

    @overload
    def __mul__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __mul__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __mul__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[D, *S]: ...
    @overload  # (B, K) * (K,)
    def __mul__[D: DType, A, *R](
        self: Tensor[D, A, *R], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # (K,) * (B, K)
    def __mul__[D: DType, A, *R](
        self: Tensor[D, *R], other: Tensor[D, A, *R] | Tensor[bool_, A, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __mul__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, *O]: ...
    @overload
    def __mul__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[D, *O]: ...
    def __mul__[D: DType, E: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[E, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return mul.op()(self, lifted)

    @overload
    def __rmul__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __rmul__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __rmul__[D: DType](self: Tensor[D, *S], other: float, /) -> Tensor[D, *S]: ...
    def __rmul__[D: DType](self, other: float, /) -> Tensor[D, *S]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return mul.op()(lifted, self)

    def __imul__(self, other: Never, /) -> Never:  # else Python runs x = x * y
        raise TypeError("Tensor is immutable")

    @overload
    def __ne__[D: DType](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __ne__[D: DType, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[bool_, *O]: ...
    @overload
    def __ne__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[bool_, *O]: ...
    def __ne__[D: DType, *R, *O](  # ty: ignore[incompatible-method-override]
        self, other: Tensor[D, *R] | float, /
    ) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            raise TypeError(f"Tensor != {type(other).__name__}")

        return ne.op()(self, lifted)

    def __neg__[N: number](self: Tensor[N, *S]) -> Tensor[N, *S]:
        return neg.op()(self)

    @overload
    def __pow__[D: floating](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[D, *S]: ...
    @overload  # (B, K) ** (K,)
    def __pow__[D: floating, A, *R](
        self: Tensor[D, A, *R], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # (K,) ** (B, K)
    def __pow__[D: floating, A, *R](
        self: Tensor[D, *R], other: Tensor[D, A, *R] | Tensor[bool_, A, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __pow__[D: floating, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, *O]: ...
    @overload
    def __pow__[D: floating, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[D, *O]: ...
    def __pow__[D: DType, E: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[E, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return pow.op()(self, lifted)

    def __rpow__[D: floating](self: Tensor[D, *S], other: float, /) -> Tensor[D, *S]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return pow.op()(lifted, self)

    def __ipow__(self, other: Never, /) -> Never:  # else Python runs x = x ** y
        raise TypeError("Tensor is immutable")

    @overload
    def __sub__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __sub__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __sub__[D: number](
        self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /
    ) -> Tensor[D, *S]: ...
    @overload  # (B, K) - (K,)
    def __sub__[D: number, A, *R](
        self: Tensor[D, A, *R], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # (K,) - (B, K)
    def __sub__[D: number, A, *R](
        self: Tensor[D, *R], other: Tensor[D, A, *R] | Tensor[bool_, A, *R], /
    ) -> Tensor[D, A, *R]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __sub__[D: number, *R, *O](
        self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /
    ) -> Tensor[D, *O]: ...
    @overload
    def __sub__[D: number, *R, *O](
        self: Tensor[bool_, *S], other: Tensor[D, *R], /
    ) -> Tensor[D, *O]: ...
    def __sub__[D: DType, E: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[E, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return sub.op()(self, lifted)

    @overload
    def __rsub__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __rsub__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
    @overload
    def __rsub__[D: number](self: Tensor[D, *S], other: float, /) -> Tensor[D, *S]: ...
    def __rsub__[D: DType](self, other: float, /) -> Tensor[D, *S]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return sub.op()(lifted, self)

    def __isub__(self, other: Never, /) -> Never:  # else Python runs x = x - y
        raise TypeError("Tensor is immutable")

    # </gen_prims: operators>

    # <gen_prims: methods>
    def argmax[*O](self, axis: int | TypeVar, *, keep: bool = False) -> Tensor[i64, *O]:
        return argmax.op(axis, keep=keep)(self)

    def astype[D: DType](self, dtype: type[D]) -> Tensor[D, *S]:
        return astype.op(dtype)(self)

    def concat[*R, *O](self, other: Tensor[DT, *R], axis: int | TypeVar) -> Tensor[DT, *O]:
        return concat.op(axis)(self, other)

    def detach(self) -> Tensor[DT, *S]:
        return detach.op()(self)

    def exp[F: floating](self: Tensor[F, *S]) -> Tensor[F, *S]:
        return exp.op()(self)

    def log[F: floating](self: Tensor[F, *S]) -> Tensor[F, *S]:
        return log.op()(self)

    @overload  # x @ W
    def __matmul__[F: floating, *B, M, K, N](
        self: Tensor[F, *B, M, K], other: Tensor[F, K, N], /
    ) -> Tensor[F, *B, M, N]: ...
    @overload
    def __matmul__[F: floating, *B, M, K, N](
        self: Tensor[F, *B, M, K], other: Tensor[F, *B, K, N], /
    ) -> Tensor[F, *B, M, N]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __matmul__[F: floating, *R, *O](
        self: Tensor[F, *S], other: Tensor[F, *R], /
    ) -> Tensor[F, *O]: ...
    def __matmul__[D: DType, *R, *O](self, other: Tensor[D, *R], /) -> Tensor[D, *O]:
        if not isinstance(other, Tensor):
            return NotImplemented

        return matmul.op()(self, other)

    def __imatmul__(self, other: Never, /) -> Never:  # else Python runs x = x @ y
        raise TypeError("Tensor is immutable")

    @overload
    def max[D: DType](self: Tensor[D, *S]) -> Tensor[D]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def max[D: DType, *O](
        self: Tensor[D, *S], axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]: ...
    def max[D: DType, *O](
        self, axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]:
        return max.op(axis, keep=keep)(self)

    @overload
    def mean[D: floating](self: Tensor[D, *S]) -> Tensor[D]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def mean[D: floating, *O](
        self: Tensor[D, *S], axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]: ...
    @overload
    def mean[D: integer | bool_](self: Tensor[D, *S]) -> Tensor[f32]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def mean[D: integer | bool_, *O](
        self: Tensor[D, *S], axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[f32, *O]: ...
    def mean[D: DType, *O](
        self, axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]:
        return mean.op(axis, keep=keep)(self)

    def reshape[*O](self, *shape: int | TypeVar) -> Tensor[DT, *O]:
        return reshape.op(*shape)(self)

    def softmax[F: floating](self: Tensor[F, *S], axis: int | TypeVar) -> Tensor[F, *S]:
        return softmax.op(axis)(self)

    def split[*O](
        self, axis: int | TypeVar, sizes: tuple[int | TypeVar, ...]
    ) -> tuple[Tensor[DT, *O], ...]:
        return split.op(axis, sizes)(self)

    def sqrt[F: floating](self: Tensor[F, *S]) -> Tensor[F, *S]:
        return sqrt.op()(self)

    @overload
    def sum(self: Tensor[bool_, *S]) -> Tensor[i64]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def sum[*O](
        self: Tensor[bool_, *S], axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[i64, *O]: ...
    @overload
    def sum[D: DType](self: Tensor[D, *S]) -> Tensor[D]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def sum[D: DType, *O](
        self: Tensor[D, *S], axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]: ...
    def sum[D: DType, *O](
        self, axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]:
        return sum.op(axis, keep=keep)(self)

    def take[*I, *O](
        self, idx: Tensor[i64, *I] | Tensor[i32, *I], axis: int | TypeVar
    ) -> Tensor[DT, *O]:
        return take.op(axis)(self, idx)

    def tanh[F: floating](self: Tensor[F, *S]) -> Tensor[F, *S]:
        return tanh.op()(self)

    def transpose[*O](self, a: int | TypeVar, b: int | TypeVar) -> Tensor[DT, *O]:
        return transpose.op(a, b)(self)

    @overload
    def var[D: floating](self: Tensor[D, *S]) -> Tensor[D]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def var[D: floating, *O](
        self: Tensor[D, *S], axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]: ...
    def var[D: DType, *O](
        self, axis: int | TypeVar | None = None, *, keep: bool = False
    ) -> Tensor[D, *O]:
        return var.op(axis, keep=keep)(self)

    @overload
    def where(self, cond: Tensor[bool_, *S], other: Tensor[DT, *S] | float) -> Tensor[DT, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def where[*C, *R, *O](
        self, cond: Tensor[bool_, *C], other: Tensor[DT, *R] | float
    ) -> Tensor[DT, *O]: ...
    def where[*C, *R, *O](
        self, cond: Tensor[bool_, *C], other: Tensor[DT, *R] | float
    ) -> Tensor[DT, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            raise TypeError(f"where: other {type(other).__name__}, expected Tensor or number")

        return where.op()(self, cond, lifted)

    # </gen_prims: methods>

    def _lift[D: DType, *A](
        self, other: Tensor[D, *A] | float
    ) -> Tensor[D, *A] | Tensor[DType] | NotImplementedType:
        if isinstance(other, Tensor):
            return other
        if not isinstance(other, (bool, int, float)):
            return NotImplemented

        dtype = promote_scalar(self._dtype, other)
        if issubclass(dtype, integer) and not -(2**dtype.digits) <= other < 2**dtype.digits:
            raise OverflowError(f"{other} does not fit in {dtype.name}")

        data = backend_of(self._data).from_numpy(np.asarray(other), dtype)
        return Tensor(data, dtype, Shape())

    def __repr__(self) -> str:
        values = np.array2string(self.to_numpy(), separator=", ", precision=4)
        return f"{self._title()}\n{values}"

    def _renamed[*A](self, shape: Shape) -> Tensor[DT, *A]:
        return Tensor(self._data, self._dtype, shape)

    def _title(self) -> str:
        return f"Tensor[{', '.join([self._dtype.__name__, *map(str, self._shape)])}]"
