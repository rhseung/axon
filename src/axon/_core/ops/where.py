# y(x, cond, other) = x if cond else other
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g if cond else 0
# ∂L/∂other = 0 if cond else g

from axon._core.dtype import DType
from axon._core.dtype import bool as bool_
from axon._core.op import Op
from axon._core.shape import Shape, broadcast
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class Where[DT: DType, *S](
    Op[Tensor[DT, *S], Tensor[bool_, *S], Tensor[DT, *S], Tensor[DT, *S]],
):
    cond: Tensor[bool_, *S]

    def forward(
        self, x: Tensor[DT, *S], cond: Tensor[bool_, *S], other: Tensor[DT, *S], /
    ) -> Tensor[DT, *S]:
        if cond.dtype is not bool_:
            raise TypeError(f"where: cond {cond.dtype.name}, expected bool")

        self.cond = cond
        shape = broadcast(broadcast(x.shape, other.shape), cond.shape)
        out: Spec[DT, *S] = Spec.of(x, other, shape=shape, op="where")

        a, b = out.cast(x, other)
        return out.wrap(out.xp.where(cond._data, a, b))

    def backward(  # ty: ignore[incompatible-method-override]  # None for cond
        self, g: Tensor[DT, *S], /
    ) -> tuple[Tensor[DT, *S], None, Tensor[DT, *S]]:
        zero: Tensor[DT, *S] = Spec.of(g, shape=Shape()).full(0)
        return g.where(self.cond, zero), None, zero.where(self.cond, g)  # inf * 0 is nan
