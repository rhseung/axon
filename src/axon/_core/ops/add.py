"""Add: 원소별 덧셈. y = a + b

- 부르는 법: operator `a + b`
- shape: a, b 는 축 이름으로 broadcast. y 는 맞춘 shape
- dtype: 두 dtype 의 승격. bool + bool 은 bool (참이 하나라도 있으면 참)
- 미분: ∂y/∂a = 1, ∂y/∂b = 1 → ga = g, gb = g (늘어난 축은 엔진이 합쳐요)
- 단계: 1단계 (MNIST)
"""

from typing import Any, cast

from axon._core.backend import backend_of
from axon._core.dtype import DType, promote
from axon._core.op import Op
from axon._core.shape import broadcast
from axon._core.tensor import Tensor


class Add[DT: DType, *S](Op[Tensor[DT, *S], Tensor[DT, *S], Tensor[DT, *S]]):
    def forward(self, a: Tensor[DT, *S], b: Tensor[DT, *S], /) -> Tensor[DT, *S]:
        # 결과의 dtype 과 shape 를 우리 규칙으로 먼저 정하고, 백엔드는 그대로 계산만 해요
        dtype, shape = promote(a.dtype, b.dtype), broadcast(a.shape, b.shape)
        backend = backend_of(a._data)
        x, y = backend.cast(a._data, dtype.name), backend.cast(b._data, dtype.name)
        total = backend.cast(backend.xp.add(x, y), dtype.name)
        return cast(Any, Tensor(total, dtype, shape))

    def backward(self, g: Tensor[DT, *S], /) -> tuple[Tensor[DT, *S], Tensor[DT, *S]]:
        return g, g
