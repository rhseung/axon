"""Add: 원소별 덧셈. y = a + b

- 부르는 법: operator `a + b`
- shape: a, b 는 축 이름으로 broadcast. y 는 맞춘 shape
- dtype: 두 dtype 의 승격. bool + bool 은 bool (참이 하나라도 있으면 참)
- 미분: ∂y/∂a = 1, ∂y/∂b = 1 → ga = g, gb = g (늘어난 축은 엔진이 합쳐요)
- 단계: 1단계 (MNIST)
"""

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Add[DT: DType, *S](Op[Tensor[DT, *S], Tensor[DT, *S], Tensor[DT, *S]]):
    def forward(self, a: Tensor[DT, *S], b: Tensor[DT, *S], /) -> Tensor[DT, *S]:
        out = Spec.of(a, b)
        x, y = out.cast(a), out.cast(b)
        return out.wrap(out.xp.add(x, y))

    def backward(self, g: Tensor[DT, *S], /) -> tuple[Tensor[DT, *S], Tensor[DT, *S]]:
        return g, g
