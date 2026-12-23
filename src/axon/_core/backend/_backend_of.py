"""backend_of: 배열을 만든 백엔드를 찾아요."""

from axon._core.backend._base import Array, Backend
from axon._core.backend._load import load


def backend_of(x: Array) -> Backend:
    """배열은 자기 모듈을 알고 있어요 (numpy, mlx.core). 그 맨 앞 이름이 백엔드 이름이에요."""
    return load(x.__array_namespace__().__name__.partition(".")[0])
