from collections.abc import Callable
from typing import Protocol, cast

import numpy as np

from axon import DType, Shape, Tensor, f64
from axon._core.backend import Backend
from axon._core.dtype import floating
from axon._core.tensor import Values

type AnyTensor = Tensor[DType, *tuple[object, ...]]


class Differentiable(Protocol):
    def forward(self, *xs: object) -> object: ...
    def backward(self, g: object, /) -> tuple[AnyTensor | None, ...]: ...


def make[D: DType, *S](
    backend: Backend, values: Values | float, dtype: type[D], *shape: int
) -> Tensor[D, *S]:
    return Tensor(backend.from_numpy(np.array(values), dtype), dtype, Shape(shape))


def exact[*S](values: Values | float, *shape: int) -> Tensor[f64, *S]:
    """f64 for check_backward. Only NumPy: MLX has no f64 on Metal."""
    return Tensor(np.array(values, np.float64), f64, Shape(shape))


def check_backward(op: Callable[[], object], *tensors: object) -> None:
    """backward against (L(x + e) - L(x - e)) / 2e with L = sum(y * g), g random."""
    xs = cast("tuple[AnyTensor, ...]", tensors)

    def run(*xs: object) -> tuple[Differentiable, tuple[AnyTensor, ...]]:
        node = cast("Differentiable", op())  # fresh, forward keeps values
        y = node.forward(*xs)
        return node, cast("tuple[AnyTensor, ...]", y if isinstance(y, tuple) else (y,))

    node, ys = run(*xs)
    rng = np.random.default_rng(0)
    gs = [rng.normal(size=y.shape) for y in ys]
    g = tuple(_like(y, a) for y, a in zip(ys, gs, strict=True))

    grads = node.backward(g if len(g) > 1 else g[0])
    assert len(grads) == len(xs)

    for i, (x, grad) in enumerate(zip(xs, grads, strict=True)):
        if not issubclass(x.dtype, floating):
            continue

        assert grad is not None
        assert x.dtype is f64

        def loss(a: np.ndarray, i: int = i, x: AnyTensor = x) -> float:
            _, out = run(*xs[:i], _like(x, a), *xs[i + 1 :])
            return sum(float((y.to_numpy() * g).sum()) for y, g in zip(out, gs, strict=True))

        expected = np.zeros(x.shape)
        for at in np.ndindex(*x.shape):
            e = np.zeros(x.shape)
            e[at] = 1e-6
            expected[at] = (loss(x.to_numpy() + e) - loss(x.to_numpy() - e)) / 2e-6

        np.testing.assert_allclose(_unbroadcast(grad, x.shape), expected, rtol=1e-6, atol=1e-6)


def _like[*S](x: Tensor[DType, *S], a: np.ndarray) -> Tensor[f64, *S]:
    return Tensor(np.array(a, np.float64), f64, x.shape)


def _unbroadcast[*S](grad: Tensor[DType, *S], shape: Shape) -> np.ndarray:
    """Sum over the axes that broadcasting added. Autodiff will do this."""
    a = grad.to_numpy()
    a = a.sum(axis=tuple(range(a.ndim - len(shape))))
    grown = tuple(i for i, n in enumerate(shape) if n == 1)
    return a.sum(axis=grown, keepdims=True)
