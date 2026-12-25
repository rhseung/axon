# y(a, b) = a - b, bool - bool is an error
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g
# ∂L/∂b = -g

from axon._core.dtype import bool as bool_
from axon._core.dtype import number
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Sub[N: number, *S](Op[Tensor[N, *S], Tensor[N, *S], Tensor[N, *S]]):
    def forward(self, a: Tensor[N, *S], b: Tensor[N, *S], /) -> Tensor[N, *S]:
        out = Spec.of(a, b, op="-")
        if out.dtype is bool_:
            raise TypeError("bool - bool: use != or .astype(i64)")

        x, y = out.cast(a, b)
        return out.wrap(out.xp.subtract(x, y))

    def backward(self, g: Tensor[N, *S], /) -> tuple[Tensor[N, *S], Tensor[N, *S]]:
        return g, -g
