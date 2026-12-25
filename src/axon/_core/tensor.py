"""Tensor. scripts/gen_prims.py writes the <gen_prims> regions."""

from collections.abc import Sequence
from types import NotImplementedType
from typing import ClassVar, Never, TypeVar, overload

import numpy as np

from axon._core.backend import Array, backend_of, load
from axon._core.dtype import DType, Kind, promote_scalar
from axon._core.primitive import Primitive
from axon._core.shape import Shape

type Values = Sequence[float | Values]

# <gen_prims: slots>
add = Primitive()
mul = Primitive()
sum = Primitive()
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
        whole = np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_
        if dtype.kind is not Kind.FLOAT and not whole and a.size:  # np.array([]) is f64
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
    def __add__(self, other: Tensor[DT, *S] | float, /) -> Tensor[DT, *S]: ...
    @overload  # (B, K) + (K,)
    def __add__[A, *R](self: Tensor[DT, A, *R], other: Tensor[DT, *R], /) -> Tensor[DT, A, *R]: ...
    @overload  # (K,) + (B, K)
    def __add__[A, *R](self: Tensor[DT, *R], other: Tensor[DT, A, *R], /) -> Tensor[DT, A, *R]: ...
    def __add__[*R, *O](self, other: Tensor[DT, *R] | float, /) -> Tensor[DT, *O]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else add.op()(self, lifted)

    def __radd__(self, other: float, /) -> Tensor[DT, *S]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else add.op()(lifted, self)

    def __iadd__(self, other: Never, /) -> Never:  # else Python runs x = x + y
        raise TypeError("Tensor is immutable")

    @overload
    def __mul__(self, other: Tensor[DT, *S] | float, /) -> Tensor[DT, *S]: ...
    @overload  # (B, K) * (K,)
    def __mul__[A, *R](self: Tensor[DT, A, *R], other: Tensor[DT, *R], /) -> Tensor[DT, A, *R]: ...
    @overload  # (K,) * (B, K)
    def __mul__[A, *R](self: Tensor[DT, *R], other: Tensor[DT, A, *R], /) -> Tensor[DT, A, *R]: ...
    def __mul__[*R, *O](self, other: Tensor[DT, *R] | float, /) -> Tensor[DT, *O]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else mul.op()(self, lifted)

    def __rmul__(self, other: float, /) -> Tensor[DT, *S]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else mul.op()(lifted, self)

    def __imul__(self, other: Never, /) -> Never:  # else Python runs x = x * y
        raise TypeError("Tensor is immutable")

    # </gen_prims: operators>

    # <gen_prims: methods>
    @overload
    def sum(self) -> Tensor[DT]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def sum[*O](self, axis: int | TypeVar, *, keep: bool = False) -> Tensor[DT, *O]: ...
    def sum[*O](self, axis: int | TypeVar | None = None, *, keep: bool = False) -> Tensor[DT, *O]:
        return sum.op(axis, keep=keep)(self)

    # </gen_prims: methods>

    def _lift[D: DType, *A](
        self, other: Tensor[D, *A] | float
    ) -> Tensor[D, *A] | Tensor[DType] | NotImplementedType:
        if isinstance(other, Tensor):
            return other
        if not isinstance(other, (bool, int, float)):
            return NotImplemented
        dtype = promote_scalar(self._dtype, other)
        if dtype.kind is Kind.INT and not -(2**dtype.digits) <= other < 2**dtype.digits:
            raise OverflowError(f"{other} does not fit in {dtype.name}")
        data = backend_of(self._data).from_numpy(np.asarray(other), dtype)
        return Tensor(data, dtype, Shape())

    def __repr__(self) -> str:
        values = np.array2string(self.to_numpy(), separator=", ", precision=4)
        return f"{self._title()}\n{values}"

    def _renamed[*A](self, shape: Shape) -> Tensor[DT, *A]:
        return Tensor(self._data, self._dtype, shape)

    def _title(self) -> str:
        return f"Tensor[{', '.join([self._dtype.name, *map(str, self._shape)])}]"
