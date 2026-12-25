# y(a, b) = [a, b] along K, n = size of a
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g[:n]
# ∂L/∂b = g[n:]

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.shape import Axis, Shape, ShapeError
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Concat[DT: DType, *A, *B, *O](Op[Tensor[DT, *A], Tensor[DT, *B], Tensor[DT, *O]]):
    at: int
    sizes: tuple[int, int]

    def __init__(self, axis: int) -> None:
        self.axis = axis

    def forward(self, a: Tensor[DT, *A], b: Tensor[DT, *B], /) -> Tensor[DT, *O]:
        if len(a.shape) != len(b.shape):
            raise ShapeError(f"cannot concat {a.shape}, {b.shape}: different number of axes")

        self.at = a.shape.position(self.axis)
        axes: list[int] = []
        for i, (x, y) in enumerate(zip(a.shape, b.shape, strict=True)):
            if i == self.at:
                self.sizes = x, y
                axes.append(x + y)  # a new size, so no name
            elif x == y:
                axes.append(x if isinstance(x, Axis) else y)
            else:
                raise ShapeError(f"cannot concat {a.shape}, {b.shape}, axis {i}: {x} != {y}")

        out = Spec.of(a, b, shape=Shape(axes), op="concat")
        return out.wrap(out.xp.concat(list(out.cast(a, b)), axis=self.at))

    def backward(self, g: Tensor[DT, *O], /) -> tuple[Tensor[DT, *A], Tensor[DT, *B]]:
        ga, gb = g.split(self.at, self.sizes)
        return ga, gb
