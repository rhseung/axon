"""Stand-ins for real sizes, so inference can run the real ops.

A named axis gets size 1. `x + y` on such tensors is a real `Add` on a one-element array, and the
result's shape comes from the same code as at runtime. New ops need no extra rule here.
"""

from functools import cache
from types import new_class

import numpy as np

from axon._core.dtype import DTYPES, DType, Kind, f64
from axon._core.shape import Axis, Shape
from axon._core.tensor import Tensor

type AnyTensor = Tensor[DType, *tuple[object, ...]]


class Var(Axis):
    """Axis `B`. Its size is unknown, or known from `MLP[784]`."""

    size: int | None

    def __new__(cls, name: str, size: int | None = None) -> Var:
        self = super().__new__(cls, name, 1)
        self.size = size
        return self

    def __eq__(self, other: object) -> bool:
        """False only if they can't be equal. An unknown size may be anything."""
        if isinstance(other, Var):
            sizes = self.size, other.size
            return self.name == other.name and (None in sizes or sizes[0] == sizes[1])
        return isinstance(other, int) and self.size in (None, int(other))

    __hash__ = Axis.__hash__

    def __repr__(self) -> str:
        return self.name if self.size is None else f"{self.name}={self.size}"


class Star(Var):
    """`*S`: any number of axes in one slot."""

    def __repr__(self) -> str:
        return f"*{self.name}"


class Count(int):
    """Result of axis math like `4 * C`: some int."""


@cache
def dtype_var(name: str) -> type[DType]:
    """`DT` in `forward[DT: DType]`."""
    keywords = {"kind": Kind.FLOAT, "digits": f64.digits, "exp": f64.exp}
    return new_class(name, (_DTypeVar,), keywords)


class _DTypeVar(DType, kind=Kind.FLOAT, digits=f64.digits, exp=f64.exp): ...


def is_dtype_var(dtype: type[DType]) -> bool:
    """Also the bounds: `Tensor[DType, B]`."""
    return dtype not in DTYPES


def stand_in(dtype: type[DType], shape: Shape) -> AnyTensor:
    real = f64 if is_dtype_var(dtype) else dtype
    ones = Tensor.from_numpy(np.ones(tuple(map(int, shape)), dtype=np.bool_), real)
    return Tensor(ones._data, dtype, shape)


def has_star(x: AnyTensor) -> bool:
    return any(isinstance(a, Star) for a in x.shape)
