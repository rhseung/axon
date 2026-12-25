# y(x) = x, in another shape
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g, back in the shape of x

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.shape import Shape, ShapeError
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Reshape[DT: DType, *S, *O](Op[Tensor[DT, *S], Tensor[DT, *O]]):
    before: Shape

    def __init__(self, *shape: int) -> None:
        self.shape = Shape(shape)

    def forward(self, x: Tensor[DT, *S], /) -> Tensor[DT, *O]:
        if x.shape.size != self.shape.size:
            sizes = f"{x.shape.size} != {self.shape.size}"
            raise ShapeError(f"reshape {x.shape} -> {self.shape}: {sizes}")

        self.before = x.shape
        out = Spec.of(x, shape=self.shape)
        return out.wrap(out.xp.reshape(out.cast(x), self.shape))

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *S]]:
        return (g.reshape(*self.before),)
