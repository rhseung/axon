# y(z, t) = mean_b(logsumexp(z[b]) - z[b, t[b]]), z: (B, K) logits, t: (B,) i64 labels
# L = loss(y), g = ∂L/∂y
# ∂L/∂z = g * (softmax(z) - onehot(t)) / B
# Own backward for numerical stability. Only net.CrossEntropy calls it.

from typing import cast

import numpy as np

from axon._core.backend import backend_of
from axon._core.dtype import bf16, f16, f32, floating, i64, integer, require_float
from axon._core.dtype import bool as bool_
from axon._core.op import Op
from axon._core.shape import Shape, ShapeError
from axon._core.tensor import Tensor


class CrossEntropy[F: floating, B, K](Op[Tensor[F, B, K], Tensor[i64, B], Tensor[F]]):
    dtype: type[F]
    z: Tensor[F, B, K]
    hot: Tensor[bool_, B, K]  # onehot(t)

    def forward(self, z: Tensor[F, B, K], t: Tensor[i64, B], /) -> Tensor[F]:
        require_float(z.dtype, "cross_entropy")
        if not issubclass(t.dtype, integer):
            raise TypeError(f"cross_entropy: labels {t.dtype.name}, expected i32 or i64")
        if len(z.shape) != 2 or z.shape[:1] != t.shape:
            raise ShapeError(f"cross_entropy: {z.shape}, {t.shape}, expected (B, K), (B,)")
        self.dtype = z.dtype
        if z.dtype in (f16, bf16):  # the sum over B may pass 65504
            z = z.astype(cast("type[F]", f32))
        b, k = z.shape
        labels = backend_of(t._data).from_numpy(np.arange(k), t.dtype)
        self.z = z
        self.hot = t.reshape(b, 1) == Tensor(labels, t.dtype, Shape((k,)))

        m = z.max(-1, keep=True)
        logsumexp = m + (z - m).exp().sum(-1, keep=True).log()
        picked = z.where(self.hot, float("-inf")).max(
            -1, keep=True
        )  # inf loss if t is not in 0..K-1
        return (logsumexp - picked).mean().astype(self.dtype)

    def backward(  # ty: ignore[incompatible-method-override]  # None for t
        self, g: Tensor[F], /
    ) -> tuple[Tensor[F, B, K], None]:
        gz = g * (self.z.softmax(-1) - self.hot) / int(self.z.shape[0])
        return gz.astype(self.dtype), None
