# y(x) = x, but ∂y/∂x = 0 by definition

from axon._core.dtype import DType
from axon._core.op import Op
from axon._core.tensor import Tensor


class Detach[DT: DType, *S](Op[Tensor[DT, *S], Tensor[DT, *S]]):
    def forward(self, x: Tensor[DT, *S], /) -> Tensor[DT, *S]:
        return Tensor(x._data, x.dtype, x.shape)
