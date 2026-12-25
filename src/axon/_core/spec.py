"""Spec: a Tensor without data."""

from dataclasses import dataclass, replace
from typing import cast, overload

import numpy as np

from axon._core.backend import Array, Backend, Namespace, backend_of
from axon._core.dtype import DType, promote
from axon._core.shape import Shape, broadcast
from axon._core.tensor import Tensor


@dataclass(frozen=True, slots=True)
class Spec[DT: DType, *S]:
    dtype: type[DT]
    shape: Shape
    backend: Backend
    common: type[DType]  # what `cast` makes of the inputs, `dtype` unless `to` changed it

    @overload
    @staticmethod
    def of[D: DType, *A](
        a: Tensor[D, *A], b: Tensor[D, *A] | None = None, /, *, op: str = "and"
    ) -> Spec[D, *A]: ...
    @overload  # ty can't read axes from a Shape, so *O is unknown
    @staticmethod
    def of[D: DType, *A, *B, *O](
        a: Tensor[D, *A], b: Tensor[D, *B] | None = None, /, *, shape: Shape, op: str = "and"
    ) -> Spec[D, *O]: ...
    @staticmethod
    def of[D: DType, *A, *B, *O](
        a: Tensor[D, *A],
        b: Tensor[D, *B] | None = None,
        /,
        *,
        shape: Shape | None = None,
        op: str = "and",
    ) -> Spec[D, *O]:
        """Promote dtypes. Broadcast shapes unless `shape` is given. `op` is for errors: `+`."""
        dtype = a.dtype
        if b is not None:
            dtype = cast("type[D]", promote(a.dtype, b.dtype, op))

        if shape is None:
            shape = a.shape if b is None else broadcast(a.shape, b.shape, op)

        return Spec(dtype, shape, backend_of(a._data), dtype)

    def to[D: DType](self, dtype: type[D]) -> Spec[D, *S]:
        """Another result dtype: i64 / i64 -> f32."""
        return replace(cast("Spec[D, *S]", self), dtype=dtype)

    @property
    def xp(self) -> Namespace[Array, object]:
        return self.backend.xp

    @overload
    def cast[D: DType, *A](self, x: Tensor[D, *A], /) -> Array: ...
    @overload
    def cast[D: DType, *A, E: DType, *B](
        self, x: Tensor[D, *A], y: Tensor[E, *B], /
    ) -> tuple[Array, Array]: ...
    def cast[D: DType, *A](self, *xs: Tensor[D, *A]) -> Array | tuple[Array, ...]:
        out = tuple(self.backend.cast(x._data, self.common) for x in xs)
        return out[0] if len(out) == 1 else out

    def full(self, number: float) -> Tensor[DT, *S]:
        one = self.backend.from_numpy(np.asarray(number), self.dtype)
        return Tensor(self.xp.broadcast_to(one, self.shape), self.dtype, self.shape)

    def wrap(self, data: Array) -> Tensor[DT, *S]:
        return Tensor(self.backend.cast(data, self.dtype), self.dtype, self.shape)
