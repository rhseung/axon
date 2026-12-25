# y(x)[n, t] = x[t, n]
# L = loss(y), g = ∂L/∂y
# ∂L/∂x[t, n] = g[n, t]

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.shape import Shape
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Transpose[DT: DType, *S, *O](Op[Tensor[DT, *S], Tensor[DT, *O]]):
    swap: tuple[int, int]

    def __init__(self, a: int, b: int) -> None:
        self.a, self.b = a, b

    def forward(self, x: Tensor[DT, *S], /) -> Tensor[DT, *O]:
        i, j = self.swap = x.shape.position(self.a), x.shape.position(self.b)
        order = list(range(len(x.shape)))
        order[i], order[j] = j, i

        out = Spec.of(x, shape=Shape(x.shape[k] for k in order))
        return out.wrap(out.xp.permute_dims(out.cast(x), tuple(order)))

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *S]]:
        return (g.transpose(*self.swap),)
