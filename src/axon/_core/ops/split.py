# y(x) = (y1, y2, ...), x = [y1, y2, ...] along K
# L = loss(y1, y2, ...), gi = ∂L/∂yi
# ∂L/∂x = [g1, g2, ...]

from functools import reduce

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.shape import Shape, ShapeError
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Split[DT: DType, *S, *O](Op[Tensor[DT, *S], tuple[Tensor[DT, *O], ...]]):
    before: Shape
    at: int

    def __init__(self, axis: int, sizes: tuple[int, ...]) -> None:
        self.axis, self.sizes = axis, sizes

    def forward(self, x: Tensor[DT, *S], /) -> tuple[Tensor[DT, *O], ...]:
        self.before, self.at = x.shape, x.shape.position(self.axis)
        if sum(self.sizes) != int(x.shape[self.at]) or any(n < 0 for n in self.sizes):
            total = " + ".join(map(str, self.sizes)) or 0
            raise ShapeError(f"cannot split {x.shape}: {total} != {x.shape[self.at]}")

        ys: list[Tensor[DT, *O]] = []
        start = 0
        for size in self.sizes:
            axes = [size if i == self.at else n for i, n in enumerate(x.shape)]
            out: Spec[DT, *O] = Spec.of(x, shape=Shape(axes))

            piece = slice(start, start + size)
            ys.append(out.wrap(out.cast(x)[(*[slice(None)] * self.at, piece)]))
            start += size

        return tuple(ys)

    def backward(self, g: tuple[Tensor[DT, *O], ...], /) -> tuple[Tensor[DT, *S]]:
        whole = reduce(lambda a, b: a.concat(b, self.at), g)
        return (whole.reshape(*self.before),)  # concat drops the name
