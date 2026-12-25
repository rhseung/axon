"""backend_of: the backend that made an array."""

from typing import cast

from axon._core.backend._array import Array
from axon._core.backend._base import Backend
from axon._core.backend._load import load


def backend_of[A: Array](x: A) -> Backend[A]:
    match x.__array_namespace__().__name__:
        case "numpy":
            return cast("Backend[A]", load("numpy"))
        case "mlx.core":
            return cast("Backend[A]", load("mlx"))
        case module:
            raise TypeError(f"unknown array type: {module}")
