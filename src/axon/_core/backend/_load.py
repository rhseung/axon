"""load: 이름으로 백엔드를 가져와요."""

from functools import cache

from axon._core.backend._base import Backend


@cache
def load(name: str) -> Backend:
    """백엔드를 가져와요. mlx 는 선택 설치라 실제로 부를 때만 import 해요."""
    match name:
        case "numpy":
            from axon._core.backend._numpy import NumPyBackend

            return NumPyBackend()
        case "mlx":
            try:
                from axon._core.backend._mlx import MLXBackend
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError("MLX 가 없어요. `axon[mlx]` 로 설치하세요") from e
            return MLXBackend()
        case "cupy":
            raise NotImplementedError("CuPy 백엔드는 아직 없어요")
        case _:
            raise ValueError(f"모르는 백엔드예요: {name!r} (numpy, mlx)")
