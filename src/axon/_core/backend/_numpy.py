"""NumPy: 표준 밖 차이만 (dtype 대응, bf16 은 ml-dtypes, 복사, 난수)."""

from collections.abc import Mapping

import ml_dtypes
import numpy as np

from axon._core.backend._base import Backend
from axon._core.dtype import DType, bf16, bool_, f16, f32, f64, i32, i64


class NumPyBackend(Backend[np.ndarray, np.dtype]):
    name = "numpy"
    xp = np
    dtypes: Mapping[type[DType], np.dtype] = {
        bool_: np.dtype(np.bool_),
        i32: np.dtype(np.int32),
        i64: np.dtype(np.int64),
        f16: np.dtype(np.float16),
        bf16: np.dtype(ml_dtypes.bfloat16),  # NumPy 에는 bf16 이 없어요
        f32: np.dtype(np.float32),
        f64: np.dtype(np.float64),
    }

    def from_numpy(self, a: np.ndarray, dtype: type[DType]) -> np.ndarray:
        return np.array(a, dtype=self.dtype(dtype))  # np.asarray 는 메모리를 나눠 써요

    def to_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.array(x)

    def compute(self, *arrays: np.ndarray) -> None:
        pass  # NumPy 는 부르는 즉시 계산해요

    def normal(self, key: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.default_rng(key).standard_normal(shape, dtype=np.float32)

    def uniform(self, key: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.default_rng(key).random(shape, dtype=np.float32)
