# y(x) = ln(x)
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g / x

from axon._core.dtype import floating, require_floating
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Log[F: floating, *S](Op[Tensor[F, *S], Tensor[F, *S]]):
    x: Tensor[F, *S]

    def forward(self, x: Tensor[F, *S], /) -> Tensor[F, *S]:
        require_floating(x.dtype, "log")

        self.x = x
        out = Spec.of(x)
        return out.wrap(out.xp.log(out.cast(x)))

    def backward(self, g: Tensor[F, *S], /) -> tuple[Tensor[F, *S]]:
        return (g / self.x,)
