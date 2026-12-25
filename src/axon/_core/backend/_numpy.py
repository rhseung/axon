"""NumPy."""

from collections.abc import Mapping

import ml_dtypes
import numpy as np

from axon._core.backend._base import Backend
from axon._core.dtype import DType, bf16, f16, f32, f64, i32, i64
from axon._core.dtype import bool as bool_


class NumPyBackend(Backend[np.ndarray, np.dtype]):
    name = "numpy"
    xp = np
    dtypes: Mapping[type[DType], np.dtype] = {
        bool_: np.dtype(np.bool_),
        i32: np.dtype(np.int32),
        i64: np.dtype(np.int64),
        f16: np.dtype(np.float16),
        bf16: np.dtype(ml_dtypes.bfloat16),
        f32: np.dtype(np.float32),
        f64: np.dtype(np.float64),
    }

    def scatter_add(
        self, x: np.ndarray, idx: np.ndarray, *, axis: int, shape: tuple[int, ...]
    ) -> np.ndarray:
        y = np.zeros(shape, x.dtype)
        np.add.at(y, (*[slice(None)] * axis, idx), x)  # ty: ignore[invalid-argument-type]
        return y

    def from_numpy(self, a: np.ndarray, dtype: type[DType]) -> np.ndarray:
        return np.array(a, dtype=self.dtype(dtype))  # np.asarray would share memory

    def to_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.array(x)

    def compute(self, *arrays: np.ndarray) -> None:
        pass  # never lazy

    def normal(self, key: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.default_rng(key).standard_normal(shape, dtype=np.float32)

    def uniform(self, key: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.default_rng(key).random(shape, dtype=np.float32)
