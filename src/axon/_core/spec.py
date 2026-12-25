"""Spec: a Tensor without data."""

from dataclasses import dataclass
from typing import cast

from axon._core.backend import Array, Backend, Namespace, backend_of
from axon._core.dtype import DType, promote
from axon._core.shape import Shape, broadcast
from axon._core.tensor import Tensor


@dataclass(frozen=True, slots=True)
class Spec[DT: DType, *S]:
    dtype: type[DT]
    shape: Shape
    backend: Backend

    @staticmethod
    def of[D: DType, *A](a: Tensor[D, *A], b: Tensor[D, *A]) -> Spec[D, *A]:
        """Promote dtypes, broadcast shapes."""
        dtype = cast("type[D]", promote(a.dtype, b.dtype))
        return Spec(dtype, broadcast(a.shape, b.shape), backend_of(a._data))

    @property
    def xp(self) -> Namespace[Array, object]:
        return self.backend.xp

    def cast[D: DType, *A](self, x: Tensor[D, *A]) -> Array:
        return self.backend.cast(x._data, self.dtype)

    def wrap(self, data: Array) -> Tensor[DT, *S]:
        return Tensor(self.backend.cast(data, self.dtype), self.dtype, self.shape)
