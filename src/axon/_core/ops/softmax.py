# y(x)[k] = exp(x[k]) / sum_j exp(x[j]), no own backward
# Computed with x - m, m = max_k x[k] detached, against overflow.

from axon._core.dtype import bf16, f16, f32, floating, require_floating
from axon._core.op import Op
from axon._core.tensor import Tensor


class Softmax[F: floating, *S](Op[Tensor[F, *S], Tensor[F, *S]]):
    def __init__(self, axis: int) -> None:
        self.axis = axis

    def forward(self, x: Tensor[F, *S], /) -> Tensor[F, *S]:
        require_floating(x.dtype, "softmax")

        if x.dtype in (f16, bf16):  # the sum may pass 65504
            return x.astype(f32).softmax(self.axis).astype(x.dtype)

        e = (x - x.max(self.axis, keep=True).detach()).exp()
        return e / e.sum(self.axis, keep=True)
