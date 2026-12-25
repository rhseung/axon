"""backend_of: 배열을 만든 백엔드를 찾아요."""

from typing import cast

from axon._core.backend._array import Array
from axon._core.backend._base import Backend
from axon._core.backend._load import load


def backend_of[A: Array](x: A) -> Backend[A]:
    """배열이 알려 주는 표준 함수 모듈의 이름으로 찾아요."""
    match x.__array_namespace__().__name__:
        case "numpy":
            return cast("Backend[A]", load("numpy"))
        case "mlx.core":
            return cast("Backend[A]", load("mlx"))
        case module:
            raise TypeError(f"unknown array type: {module}")
