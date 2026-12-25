"""Backend: 백엔드마다 다른 것만 모은 바탕 클래스."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar, Literal

import numpy as np

from axon._core.backend._array import Array
from axon._core.backend._namespace import Axes, Namespace

type DTypeName = Literal["bool_", "i32", "i64", "f16", "bf16", "f32", "f64"]


class Backend[A: Array = Array, D = object](ABC):
    """배열 라이브러리 하나를 감싸요. A 는 배열, D 는 dtype 객체의 타입이에요.

    계산은 여기 없어요. 연산은 `backend_of(x).xp` 의 표준 함수를 써요.

    여기에는 표준 함수만으로는 결과가 갈리는 것만 둬요: dtype 이름, 결과 dtype, 합, NumPy 와
    주고받기, 미뤄 둔 계산 끝내기, 난수.
    """

    name: ClassVar[str]
    xp: Namespace[A, D]  # numpy, mlx.core
    dtypes: Mapping[DTypeName, D]  # 우리 이름 → 라이브러리의 dtype 객체

    def dtype(self, name: DTypeName) -> D:
        """우리 이름을 라이브러리의 dtype 객체로 바꿔요."""
        return self.dtypes[name]

    def dtype_name(self, x: A) -> DTypeName:
        """배열의 dtype 을 우리 이름으로 돌려줘요."""
        for name, dtype in self.dtypes.items():
            if x.dtype == dtype:
                return name
        raise TypeError(f"axon 에 없는 dtype 이에요: {x.dtype}")

    def cast(self, x: A, dtype: DTypeName) -> A:
        """계산 결과를 우리가 정한 dtype 의 배열로 맞춰요.

        같은 표준 함수도 결과 dtype 이 달라요 (argmax 는 NumPy i64, MLX uint32).
        NumPy 는 0차원 결과를 배열이 아니라 스칼라로 주기도 해서 asarray 를 먼저 거쳐요.
        """
        x = self.xp.asarray(x)
        target = self.dtype(dtype)
        return x if x.dtype == target else self.xp.astype(x, target)

    def sum(
        self,
        x: A,
        *,
        axis: Axes,
        dtype: DTypeName,
        keepdims: bool = False,
    ) -> A:
        """axis 를 따라 더해요. 더하기 전에 넉넉한 dtype 으로 올려요.

        - bf16 은 유효 숫자가 8비트라 256 + 1 = 256 이에요. 1 을 1000번 더하면 256 에서 멈춰요.
          그래서 16비트 실수는 f32 로 더하고 마지막에 한 번만 반올림해요.
        - 정수는 결과 dtype 으로 먼저 올려야 더하는 도중에 넘치지 않아요.
        """
        wide: DTypeName = "f32" if dtype in ("f16", "bf16") else dtype
        total = self.xp.sum(self.cast(x, wide), axis=axis, keepdims=True)
        return self.cast(total if keepdims else self.xp.squeeze(total, axis=axis), dtype)

    @abstractmethod
    def from_numpy(self, a: np.ndarray, dtype: DTypeName) -> A:
        """NumPy 배열을 복사해 와요. 원본을 나중에 고쳐도 텐서는 그대로예요."""

    @abstractmethod
    def to_numpy(self, x: A) -> np.ndarray:
        """NumPy 배열로 복사해 줘요. 받은 쪽이 고쳐도 텐서는 그대로예요."""

    @abstractmethod
    def compute(self, *arrays: A) -> None:
        """미뤄 둔 계산을 지금 끝내요. 이미 계산된 배열이면 아무 일도 없어요.

        MLX 는 값을 읽을 때까지 계산을 미루고, 그때까지 필요한 입력을 전부 붙잡고 있어요.
        학습 루프에서 값을 한 번도 안 읽으면 스텝마다 계산과 배치가 쌓여요. 새 파라미터만 넘기면
        그걸 만드는 데 쓴 m, v 도 같이 계산돼요.
        """

    @abstractmethod
    def normal(self, key: int, shape: tuple[int, ...]) -> A:
        """표준정규분포 N(0, 1) 의 f32 배열. key 가 같으면 값도 같아요.

        key 는 0 이상 2^64 미만이에요. 백엔드끼리는 생성기가 달라서 값이 달라요.
        """

    @abstractmethod
    def uniform(self, key: int, shape: tuple[int, ...]) -> A:
        """[0, 1) 균등분포의 f32 배열. key 규칙은 normal 과 같아요."""
