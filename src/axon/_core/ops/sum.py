# y(x) = sum_k x[k]
# L = loss(y), g = ∂L/∂y
# ∂L/∂x[k] = g

from typing import cast

from axon._core.dtype import DType, i64
from axon._core.dtype import bool as bool_
from axon._core.op import Op
from axon._core.reduction import Reduction
from axon._core.shape import Shape
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Sum[DT: DType, *S, *O](Op[Tensor[DT, *S], Tensor[DT, *O]]):
    shape: Shape  # of x
    over: Reduction

    def __init__(self, axis: int | None = None, *, keep: bool = False) -> None:
        self.axis, self.keep = axis, keep

    def forward(self, x: Tensor[DT, *S], /) -> Tensor[DT, *O]:
        self.shape = x.shape
        self.over = Reduction.of(x.shape, self.axis, keep=self.keep)

        out = Spec.of(x, shape=self.over.out)
        if x.dtype is bool_:
            out = out.to(cast("type[DT]", i64))

        axes = self.over.axes
        total = out.backend.sum(out.cast(x), axis=axes, dtype=out.dtype, keepdims=self.keep)
        return out.wrap(total)

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *S]]:
        ones: Tensor[DT, *S] = Spec.of(g, shape=self.shape).full(1)
        return (g.reshape(*self.over.kept) * ones,)
