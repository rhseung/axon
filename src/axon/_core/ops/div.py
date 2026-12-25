# y(a, b) = a / b, i64 / i64 -> f32
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g / b
# ∂L/∂b = -g * a / b**2

from typing import cast

from axon._core.dtype import Kind, f32, floating
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Div[F: floating, *S](Op[Tensor[F, *S], Tensor[F, *S], Tensor[F, *S]]):
    b: Tensor[F, *S]
    y: Tensor[F, *S]

    def forward(self, a: Tensor[F, *S], b: Tensor[F, *S], /) -> Tensor[F, *S]:
        out = Spec.of(a, b, op="/")
        if out.dtype.kind is not Kind.FLOAT:
            out = out.to(cast("type[F]", f32))  # no gradient, so F needs no ints
        x, y = out.cast(a, b)
        self.b, self.y = b, out.wrap(out.xp.divide(x, y))
        return self.y

    def backward(self, g: Tensor[F, *S], /) -> tuple[Tensor[F, *S], Tensor[F, *S]]:
        ga = g / self.b
        return ga, -ga * self.y
