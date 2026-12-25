# y(a, b) = a**b
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g * b * a**(b - 1)
# ∂L/∂b = g * y * ln(a) for a > 0

from axon._core.dtype import floating, require_floating
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Pow[F: floating, *S](Op[Tensor[F, *S], Tensor[F, *S], Tensor[F, *S]]):
    a: Tensor[F, *S]
    b: Tensor[F, *S]
    y: Tensor[F, *S]

    def forward(self, a: Tensor[F, *S], b: Tensor[F, *S], /) -> Tensor[F, *S]:
        out = Spec.of(a, b, op="**")
        require_floating(out.dtype, "**")

        self.a, self.b = a, b
        x, y = out.cast(a, b)
        self.y = out.wrap(out.xp.pow(x, y))
        return self.y

    def backward(self, g: Tensor[F, *S], /) -> tuple[Tensor[F, *S], Tensor[F, *S]]:
        a, b = self.a, self.b
        less = (b - 1).where(b != 0, 1)  # at a = b = 0: 0 * 0**-1 is nan
        return g * b * a**less, g * self.y * a.where(a > 0, 1).log()
