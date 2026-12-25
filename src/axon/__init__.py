"""axon: a deep learning framework from scratch."""

from axon._core import ops as _ops  # noqa: F401  (fills the op slots)
from axon._core.dtype import DType, bf16, f16, f32, f64, floating, i32, i64, integer
from axon._core.dtype import bool as bool  # noqa: A004  (not in __all__: `import *`)
from axon._core.fn import Fn
from axon._core.shape import Shape
from axon._core.tensor import Tensor

__all__ = [
    "DType",
    "Fn",
    "Shape",
    "Tensor",
    "bf16",
    "f16",
    "f32",
    "f64",
    "floating",
    "i32",
    "i64",
    "integer",
]
