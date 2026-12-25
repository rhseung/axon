# y(x) = e**x
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g * y

from axon._core.dtype import floating, require_float
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Exp[F: floating, *S](Op[Tensor[F, *S], Tensor[F, *S]]):
    y: Tensor[F, *S]

    def forward(self, x: Tensor[F, *S], /) -> Tensor[F, *S]:
        require_float(x.dtype, "exp")

        out = Spec.of(x)
        self.y = out.wrap(out.xp.exp(out.cast(x)))
        return self.y

    def backward(self, g: Tensor[F, *S], /) -> tuple[Tensor[F, *S]]:
        return (g * self.y,)
