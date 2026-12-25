"""MLX."""

from collections.abc import Mapping

import mlx.core as mx
import numpy as np

from axon._core.backend._base import Backend
from axon._core.backend._numpy import NumPyBackend
from axon._core.dtype import DType, bf16, f16, f32, f64, i32, i64
from axon._core.dtype import bool as bool_


class MLXBackend(Backend[mx.array, mx.Dtype]):
    name = "mlx"
    xp = mx
    dtypes: Mapping[type[DType], mx.Dtype] = {
        bool_: mx.bool_,
        i32: mx.int32,
        i64: mx.int64,
        f16: mx.float16,
        bf16: mx.bfloat16,
        f32: mx.float32,
        f64: mx.float64,
    }

    def dtype(self, dtype: type[DType]) -> mx.Dtype:
        if dtype is f64 and mx.default_device().type == mx.gpu:
            raise TypeError("no f64 on Metal, use f32 or NumPy")
        return super().dtype(dtype)

    def scatter_add(
        self, x: mx.array, idx: mx.array, *, axis: int, shape: tuple[int, ...]
    ) -> mx.array:
        return mx.zeros(shape, x.dtype).at[(*[slice(None)] * axis, idx)].add(x)

    def from_numpy(self, a: np.ndarray, dtype: type[DType]) -> mx.array:
        # round in NumPy: no f64 on the GPU, same values in both backends
        target = self.dtype(dtype)
        return mx.array(np.asarray(a, dtype=NumPyBackend.dtypes[dtype]), dtype=target)

    def to_numpy(self, x: mx.array) -> np.ndarray:
        if x.dtype == mx.bfloat16:  # unknown to NumPy, so move the bits
            return np.array(x.view(mx.uint16)).view(NumPyBackend.dtypes[bf16])
        return np.array(x)  # np.asarray would share memory

    def compute(self, *arrays: mx.array) -> None:
        mx.eval(*arrays)

    def normal(self, key: int, shape: tuple[int, ...]) -> mx.array:
        return mx.random.normal(shape, dtype=mx.float32, key=mx.random.key(key))

    def uniform(self, key: int, shape: tuple[int, ...]) -> mx.array:
        return mx.random.uniform(shape=shape, dtype=mx.float32, key=mx.random.key(key))
