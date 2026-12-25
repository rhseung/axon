# y(x) = max_k x[k]
# L = loss(y), g = ∂L/∂y
# ∂L/∂x[k] = g if x[k] == y else 0, shared on ties

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.reduction import Reduction
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Max[DT: DType, *S, *O](Op[Tensor[DT, *S], Tensor[DT, *O]]):
    x: Tensor[DT, *S]
    y: Tensor[DT, *O]
    over: Reduction

    def __init__(self, axis: int | None = None, *, keep: bool = False) -> None:
        self.axis, self.keep = axis, keep

    def forward(self, x: Tensor[DT, *S], /) -> Tensor[DT, *O]:
        self.x = x
        self.over = Reduction.of(x.shape, self.axis, keep=self.keep)

        out = Spec.of(x, shape=self.over.out)
        top = out.xp.max(out.cast(x), axis=self.over.axes, keepdims=True)
        self.y = out.wrap(out.xp.reshape(top, out.shape))
        return self.y

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *S]]:
        kept = self.over.kept
        top = self.x == self.y.reshape(*kept)
        ties = top.sum(self.axis, keep=True).astype(g.dtype)
        return (g.reshape(*kept) * top / ties,)
