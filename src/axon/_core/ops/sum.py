# y(x) = sum_k x[k]
# L = loss(y), g = ∂L/∂y
# ∂L/∂x[k] = g

from typing import cast

from axon._core.dtype import DType, bool_, i64
from axon._core.op import Op
from axon._core.shape import Shape
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Sum[DT: DType, *S, *O](Op[Tensor[DT, *S], Tensor[DT, *O]]):
    shape: Shape  # of x
    kept: Shape  # (B, K) -> (B, 1)

    def __init__(self, axis: int | None = None, *, keep: bool = False) -> None:
        self.axis, self.keep = axis, keep

    def forward(self, x: Tensor[DT, *S], /) -> Tensor[DT, *O]:
        every = tuple(range(len(x.shape)))
        axes = every if self.axis is None else (x.shape.position(self.axis),)
        self.shape = x.shape
        self.kept = Shape(1 if i in axes else x.shape[i] for i in every)
        left = Shape(x.shape[i] for i in every if i not in axes)
        out = Spec.of(x, shape=self.kept if self.keep else left)
        if x.dtype is bool_:
            out = out.to(cast("type[DT]", i64))
        total = out.backend.sum(out.cast(x), axis=axes, dtype=out.dtype, keepdims=self.keep)
        return out.wrap(total)

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *S]]:
        ones: Tensor[DT, *S] = Spec.of(g, shape=self.shape).full(1)
        return (g.reshape(*self.kept) * ones,)
