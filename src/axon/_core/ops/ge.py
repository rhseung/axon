# y(a, b) = a >= b, bool mask, no gradient

from axon._core.dtype import DType
from axon._core.dtype import bool as bool_
from axon._core.op import Op
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Ge[DT: DType, *S](Op[Tensor[DT, *S], Tensor[DT, *S], Tensor[bool_, *S]]):
    def forward(self, a: Tensor[DT, *S], b: Tensor[DT, *S], /) -> Tensor[bool_, *S]:
        out = Spec.of(a, b, op=">=").returns(bool_)
        x, y = out.cast(a, b)
        return out.wrap(out.xp.greater_equal(x, y))
