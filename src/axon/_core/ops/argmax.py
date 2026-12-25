# y(x) = argmax_k x[k], (B, K) -> (B,) in i64, no gradient

from axon._core.dtype import DType, i64
from axon._core.op import Op
from axon._core.reduction import Reduction
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class ArgMax[DT: DType, *S, *O](Op[Tensor[DT, *S], Tensor[i64, *O]]):
    def __init__(self, axis: int, *, keep: bool = False) -> None:
        self.axis, self.keep = axis, keep

    def forward(self, x: Tensor[DT, *S], /) -> Tensor[i64, *O]:
        over = Reduction.of(x.shape, self.axis, keep=self.keep)
        out = Spec.of(x, shape=over.out).returns(i64)
        at = out.xp.argmax(out.cast(x), axis=over.axes[0], keepdims=True)
        return out.wrap(out.xp.reshape(at, out.shape))
