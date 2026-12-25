# y(x) = x, in another dtype
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g, cast back to x.dtype

from axon._core.dtype import DType, require_dtype
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class AsType[A: DType, B: DType, *S](Op[Tensor[A, *S], Tensor[B, *S]]):
    before: type[A]

    def __init__(self, dtype: type[B]) -> None:
        require_dtype(dtype)

        self.dtype = dtype

    def forward(self, x: Tensor[A, *S], /) -> Tensor[B, *S]:
        self.before = x.dtype
        out = Spec.of(x).returns(self.dtype)
        return out.wrap(out.cast(x))

    def backward(self, g: Tensor[B, *S], /) -> tuple[Tensor[A, *S]]:
        return (g.astype(self.before),)
