# y(x) = -x
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = -g

from axon._core.dtype import bool as bool_
from axon._core.dtype import number
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Neg[N: number, *S](Op[Tensor[N, *S], Tensor[N, *S]]):
    def forward(self, x: Tensor[N, *S], /) -> Tensor[N, *S]:
        out = Spec.of(x)
        if out.dtype is bool_:
            raise TypeError("-bool: use .astype(i64)")
        return out.wrap(out.xp.negative(out.cast(x)))

    def backward(self, g: Tensor[N, *S], /) -> tuple[Tensor[N, *S]]:
        return (-g,)
