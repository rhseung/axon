# y(w, idx)[b, t] = w[idx[b, t]]
# L = loss(y), g = ∂L/∂y
# ∂L/∂w[v] = sum of g[b, t] where idx[b, t] == v

from axon._core.dtype import DType, i64, integer
from axon._core.op import Op
from axon._core.ops.scatter_add import ScatterAdd
from axon._core.shape import Shape
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Take[DT: DType, *S, *I, *O](Op[Tensor[DT, *S], Tensor[i64, *I], Tensor[DT, *O]]):
    idx: Tensor[i64, *I]
    at: int
    size: int

    def __init__(self, axis: int) -> None:
        self.axis = axis

    def forward(self, w: Tensor[DT, *S], idx: Tensor[i64, *I], /) -> Tensor[DT, *O]:
        if not issubclass(idx.dtype, integer):
            raise TypeError(f"take: idx {idx.dtype.name}, expected i32 or i64")

        self.idx, self.at = idx, w.shape.position(self.axis)
        before, (self.size, *after) = w.shape[: self.at], w.shape[self.at :]

        out = Spec.of(w, shape=Shape((*before, *idx.shape, *after)))
        return out.wrap(out.xp.take(out.cast(w), idx._data, axis=self.at))

    def backward(  # ty: ignore[incompatible-method-override]  # None for idx
        self, g: Tensor[DT, *O], /
    ) -> tuple[Tensor[DT, *S], None]:
        return ScatterAdd(self.at, self.size)(g, self.idx), None
