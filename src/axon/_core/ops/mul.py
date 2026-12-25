# y(a, b) = a * b
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g * b
# ∂L/∂b = g * a

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Mul[DT: DType, *S](Op[Tensor[DT, *S], Tensor[DT, *S], Tensor[DT, *S]]):
    a: Tensor[DT, *S]
    b: Tensor[DT, *S]

    def forward(self, a: Tensor[DT, *S], b: Tensor[DT, *S], /) -> Tensor[DT, *S]:
        self.a, self.b = a, b
        out = Spec.of(a, b, op="*")
        x, y = out.cast(a, b)
        return out.wrap(out.xp.multiply(x, y))

    def backward(self, g: Tensor[DT, *S], /) -> tuple[Tensor[DT, *S], Tensor[DT, *S]]:
        return g * self.b, g * self.a
