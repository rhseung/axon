"""Backend: what differs between array libraries."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar

import numpy as np

from axon._core.backend._array import Array
from axon._core.backend._namespace import Axes, Namespace
from axon._core.dtype import DType, bf16, f16, f32


class Backend[A: Array = Array, D = object](ABC):
    """A: array, D: dtype object. Ops compute with `xp`."""

    name: ClassVar[str]
    xp: Namespace[A, D]  # numpy, mlx.core
    dtypes: Mapping[type[DType], D]  # f32 -> np.dtype(np.float32)

    def dtype(self, dtype: type[DType]) -> D:
        """f32 -> np.dtype(np.float32)"""
        return self.dtypes[dtype]

    def dtype_of(self, x: A) -> type[DType]:
        """np.dtype(np.float32) -> f32"""
        for dtype, native in self.dtypes.items():
            if x.dtype == native:
                return dtype
        raise TypeError(f"unsupported dtype: {x.dtype}")

    def cast(self, x: A, dtype: type[DType]) -> A:
        """Result dtypes differ: argmax is i64 in NumPy, uint32 in MLX."""
        x = self.xp.asarray(x)  # NumPy may give a scalar for 0-d
        target = self.dtype(dtype)
        return x if x.dtype == target else self.xp.astype(x, target)

    def sum(
        self,
        x: A,
        *,
        axis: Axes,
        dtype: type[DType],
        keepdims: bool = False,
    ) -> A:
        """Casts before adding: 256 + 1 = 256 in bf16, and i32 may overflow midway."""
        wide = f32 if dtype in (f16, bf16) else dtype
        total = self.xp.sum(self.cast(x, wide), axis=axis, keepdims=True)
        return self.cast(total if keepdims else self.xp.squeeze(total, axis=axis), dtype)

    @abstractmethod
    def scatter_add(self, x: A, idx: A, *, axis: int, shape: tuple[int, ...]) -> A:
        """zeros(shape), then y[idx] += x along `axis`. A repeated idx adds up."""

    @abstractmethod
    def from_numpy(self, a: np.ndarray, dtype: type[DType]) -> A:
        """Copies."""

    @abstractmethod
    def to_numpy(self, x: A) -> np.ndarray:
        """Copies."""

    @abstractmethod
    def compute(self, *arrays: A) -> None:
        """Finish lazy work. In MLX, unread steps pile up and keep their batches alive.

        New parameters are enough: the m, v behind them get computed too.
        """

    @abstractmethod
    def normal(self, key: int, shape: tuple[int, ...]) -> A:
        """N(0, 1) in f32. 0 <= key < 2**64. Values differ between backends."""

    @abstractmethod
    def uniform(self, key: int, shape: tuple[int, ...]) -> A:
        """[0, 1) in f32."""
