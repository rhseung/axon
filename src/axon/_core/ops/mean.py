# y(x) = sum_k x[k] / K, no own backward

from typing import cast

from axon._core.dtype import bf16, f16, f32, floating, i32, i64
from axon._core.op import Op
from axon._core.reduction import Reduction
from axon._core.tensor import Tensor


class Mean[F: floating, *S, *O](Op[Tensor[F, *S], Tensor[F, *O]]):
    def __init__(self, axis: int | None = None, *, keep: bool = False) -> None:
        self.axis, self.keep = axis, keep

    def forward(self, x: Tensor[F, *S], /) -> Tensor[F, *O]:
        if x.dtype in (f16, bf16):  # f16 ends at 65504
            return x.astype(f32).mean(self.axis, keep=self.keep).astype(x.dtype)

        count = Reduction.of(x.shape, self.axis, keep=self.keep).count
        if x.dtype is i32:  # the sum may overflow
            x = x.astype(cast("type[F]", i64))

        return x.sum(self.axis, keep=self.keep) / count
