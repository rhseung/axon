# y(x, idx) = zeros, then y[idx] += x, the backward of take, no Tensor method
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g[idx]

from axon._core.dtype import DType, bf16, f16, f32, i64
from axon._core.op import Op
from axon._core.shape import Shape
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class ScatterAdd[DT: DType, *S, *I, *O](Op[Tensor[DT, *S], Tensor[i64, *I], Tensor[DT, *O]]):
    idx: Tensor[i64, *I]

    def __init__(self, axis: int, size: int) -> None:
        """idx replaced the axis at position `axis`, which had this size."""
        self.axis, self.size = axis, size

    def forward(self, x: Tensor[DT, *S], idx: Tensor[i64, *I], /) -> Tensor[DT, *O]:
        self.idx = idx

        before, after = x.shape[: self.axis], x.shape[self.axis + len(idx.shape) :]
        out = Spec.of(x, shape=Shape((*before, self.size, *after)))

        wide = f32 if x.dtype in (f16, bf16) else x.dtype  # 256 + 1 = 256 in bf16
        added = out.backend.scatter_add(
            out.backend.cast(x._data, wide), idx._data, axis=self.axis, shape=out.shape
        )
        return out.wrap(added)

    def backward(  # ty: ignore[incompatible-method-override]  # None for idx
        self, g: Tensor[DT, *O], /
    ) -> tuple[Tensor[DT, *S], None]:
        return g.take(self.idx, self.axis), None
