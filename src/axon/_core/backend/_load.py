"""load: 이름으로 백엔드를 가져와요."""

from typing import Any, Literal

from axon._core.backend._base import Backend

type BackendName = Literal["numpy", "mlx", "cupy"]

_loaded: dict[str, Backend[Any]] = {}


def load(name: BackendName) -> Backend[Any]:
    """백엔드를 가져와요. 한 번 만든 것은 다시 써요.

    functools.cache 를 쓰면 ty 가 인자 타입을 잃어서 `load("torch")` 를 못 잡아요.
    """
    if name not in _loaded:
        _loaded[name] = _create(name)
    return _loaded[name]


def _create(name: BackendName) -> Backend[Any]:
    match name:
        case "numpy":
            from axon._core.backend._numpy import NumPyBackend

            return NumPyBackend()
        case "mlx":  # 선택 설치라 실제로 부를 때만 import 해요
            try:
                from axon._core.backend._mlx import MLXBackend
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError("MLX 가 없어요. `axon[mlx]` 로 설치하세요") from e
            return MLXBackend()
        case "cupy":
            raise NotImplementedError("CuPy 백엔드는 아직 없어요")
        case _:
            raise ValueError(f"모르는 백엔드예요: {name!r} (numpy, mlx)")
