# y(a, b) = a + b
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g
# ∂L/∂b = g

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Add[DT: DType, *S](Op[Tensor[DT, *S], Tensor[DT, *S], Tensor[DT, *S]]):
    def forward(self, a: Tensor[DT, *S], b: Tensor[DT, *S], /) -> Tensor[DT, *S]:
        out = Spec.of(a, b, op="+")
        x, y = out.cast(a, b)
        return out.wrap(out.xp.add(x, y))

    def backward(self, g: Tensor[DT, *S], /) -> tuple[Tensor[DT, *S], Tensor[DT, *S]]:
        return g, g
