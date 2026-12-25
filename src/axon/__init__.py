"""axon: a deep learning framework from scratch."""

from axon._core import ops as _ops  # noqa: F401  (fills the op slots)
from axon._core.dtype import Bool, DType, Float, Int, bf16, bool_, f16, f32, f64, i32, i64
from axon._core.fn import Fn
from axon._core.shape import Shape
from axon._core.tensor import Tensor

__all__ = [
    "Bool",
    "DType",
    "Float",
    "Fn",
    "Int",
    "Shape",
    "Tensor",
    "bf16",
    "bool_",
    "f16",
    "f32",
    "f64",
    "i32",
    "i64",
]
