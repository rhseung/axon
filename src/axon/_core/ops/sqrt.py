# y(x) = sqrt(x)
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g / (2 * y)

from axon._core.dtype import floating, require_floating
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Sqrt[F: floating, *S](Op[Tensor[F, *S], Tensor[F, *S]]):
    y: Tensor[F, *S]

    def forward(self, x: Tensor[F, *S], /) -> Tensor[F, *S]:
        require_floating(x.dtype, "sqrt")

        out = Spec.of(x)
        self.y = out.wrap(out.xp.sqrt(out.cast(x)))
        return self.y

    def backward(self, g: Tensor[F, *S], /) -> tuple[Tensor[F, *S]]:
        return (g / (2 * self.y),)
