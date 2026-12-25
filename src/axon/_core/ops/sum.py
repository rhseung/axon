# y(x) = x.sum(K)
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g spread along K

from axon._core.dtype import DType, bool_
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
        if x.dtype is bool_:
            raise TypeError("sum of bool_ is not supported yet")  # needs an i64 result
        every = tuple(range(len(x.shape)))
        axes = every if self.axis is None else (x.shape.position(self.axis),)
        self.shape = x.shape
        self.kept = Shape(1 if i in axes else x.shape[i] for i in every)
        left = Shape(x.shape[i] for i in every if i not in axes)
        out = Spec.of(x, shape=self.kept if self.keep else left)
        total = out.backend.sum(out.cast(x), axis=axes, dtype=out.dtype, keepdims=self.keep)
        return out.wrap(total)

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *S]]:
        # TODO: Tensor ops once reshape exists, for 2nd derivatives
        gx = Spec.of(g, shape=self.shape)
        kept = gx.xp.reshape(gx.cast(g), self.kept)
        return (gx.wrap(gx.xp.broadcast_to(kept, self.shape)),)
