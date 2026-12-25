# y(x) = mean((x - mean(x))**2) along K, no own backward

from axon._core.dtype import bf16, f16, f32, floating, require_floating
from axon._core.op import Op
from axon._core.tensor import Tensor


class Var[F: floating, *S, *O](Op[Tensor[F, *S], Tensor[F, *O]]):
    def __init__(self, axis: int | None = None, *, keep: bool = False) -> None:
        self.axis, self.keep = axis, keep

    def forward(self, x: Tensor[F, *S], /) -> Tensor[F, *O]:
        require_floating(x.dtype, "var")

        if x.dtype in (f16, bf16):  # 300**2 is inf in f16
            return x.astype(f32).var(self.axis, keep=self.keep).astype(x.dtype)

        d = x - x.mean(self.axis, keep=True)
        return (d * d).mean(self.axis, keep=self.keep)
