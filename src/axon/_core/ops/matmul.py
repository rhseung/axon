# y(a, b) = a @ b, (..., M, K) @ (..., K, N) -> (..., M, N)
# The inner axes need the same name, not only the same size.
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g @ b.T
# ∂L/∂b = a.T @ g

from axon._core.dtype import floating, require_floating
from axon._core.op import Op
from axon._core.shape import Shape, ShapeError, broadcast
from axon._core.spec import Spec
from axon._core.tensor import Tensor


class MatMul[F: floating, *B, M, K, N](
    Op[Tensor[F, *B, M, K], Tensor[F, *B, K, N], Tensor[F, *B, M, N]]
):
    a: Tensor[F, *B, M, K]
    b: Tensor[F, *B, K, N]

    def forward(self, a: Tensor[F, *B, M, K], b: Tensor[F, *B, K, N], /) -> Tensor[F, *B, M, N]:
        if len(a.shape) < 2 or len(b.shape) < 2:
            raise ShapeError(f"cannot multiply {a.shape} @ {b.shape}: expected 2 or more axes")
        if a.shape[-1] != b.shape[-2]:
            sizes = f"{a.shape[-1]} != {b.shape[-2]}"
            raise ShapeError(f"cannot multiply {a.shape} @ {b.shape}: {sizes}")

        self.a, self.b = a, b
        batch = broadcast(Shape(a.shape[:-2]), Shape(b.shape[:-2]), "@")
        shape = Shape((*batch, a.shape[-2], b.shape[-1]))
        out: Spec[F, *B, M, N] = Spec.of(a, b, shape=shape, op="@")
        require_floating(out.dtype, "@")

        x, y = out.cast(a, b)
        return out.wrap(out.xp.matmul(x, y))

    def backward(
        self, g: Tensor[F, *B, M, N], /
    ) -> tuple[Tensor[F, *B, M, K], Tensor[F, *B, K, N]]:
        return g @ self.b.transpose(-1, -2), self.a.transpose(-1, -2) @ g
