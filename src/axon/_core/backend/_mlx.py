"""MLX: 표준 밖 차이만 (dtype 대응, Metal 에서 f64 오류, bf16 내보내기, 지연 계산, 난수)."""

from collections.abc import Mapping

import mlx.core as mx
import numpy as np

from axon._core.backend._base import Backend
from axon._core.backend._numpy import NumPyBackend
from axon._core.dtype import DType, bf16, bool_, f16, f32, f64, i32, i64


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
            raise TypeError("Metal 은 f64 를 계산하지 못해요. f32 를 쓰거나 NumPy 백엔드를 쓰세요")
        return super().dtype(dtype)

    def from_numpy(self, a: np.ndarray, dtype: type[DType]) -> mx.array:
        # 반올림은 NumPy 쪽에서 끝내요. f64 배열을 GPU 로 보내지 않고, 두 백엔드의 값도 같아져요.
        target = self.dtype(dtype)
        return mx.array(np.asarray(a, dtype=NumPyBackend.dtypes[dtype]), dtype=target)

    def to_numpy(self, x: mx.array) -> np.ndarray:
        if x.dtype == mx.bfloat16:  # NumPy 가 모르는 형식이라 비트 그대로 옮겨서 이름만 바꿔요
            return np.array(x.view(mx.uint16)).view(NumPyBackend.dtypes[bf16])
        return np.array(x)  # np.asarray 는 MLX 와 메모리를 나눠 써요

    def compute(self, *arrays: mx.array) -> None:
        mx.eval(*arrays)

    def normal(self, key: int, shape: tuple[int, ...]) -> mx.array:
        return mx.random.normal(shape, dtype=mx.float32, key=mx.random.key(key))

    def uniform(self, key: int, shape: tuple[int, ...]) -> mx.array:
        return mx.random.uniform(shape=shape, dtype=mx.float32, key=mx.random.key(key))
