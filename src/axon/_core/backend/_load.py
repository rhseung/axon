"""load: 이름으로 백엔드를 가져와요."""

from typing import TYPE_CHECKING, Literal, overload

from axon._core.backend._numpy import NumPyBackend

if TYPE_CHECKING:
    from axon._core.backend._mlx import MLXBackend

type BackendName = Literal["numpy", "mlx", "cupy"]

_loaded: dict[str, NumPyBackend | MLXBackend] = {}


@overload
def load(name: Literal["numpy"]) -> NumPyBackend: ...
@overload
def load(name: Literal["mlx"]) -> MLXBackend: ...
@overload
def load(name: BackendName) -> NumPyBackend | MLXBackend: ...
def load(name: BackendName) -> NumPyBackend | MLXBackend:
    """백엔드를 가져와요. 한 번 만든 것은 다시 써요.

    functools.cache 를 쓰면 ty 가 인자 타입을 잃어서 `load("torch")` 를 못 잡아요.
    """
    if name not in _loaded:
        _loaded[name] = _create(name)
    return _loaded[name]


def _create(name: BackendName) -> NumPyBackend | MLXBackend:
    match name:
        case "numpy":
            return NumPyBackend()
        case "mlx":  # 선택 설치라 실제로 부를 때만 import 해요
            try:
                from axon._core.backend._mlx import MLXBackend
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError("MLX not found, install axon[mlx]") from e
            return MLXBackend()
        case "cupy":
            raise NotImplementedError("CuPy is not supported yet")
        case _:
            raise ValueError(f"backend {name!r}, expected 'numpy' or 'mlx'")
