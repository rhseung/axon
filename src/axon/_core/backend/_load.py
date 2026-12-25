"""load: backend by name."""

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
    # not functools.cache: ty would lose the argument type and accept load("torch")
    if name not in _loaded:
        _loaded[name] = _create(name)
    return _loaded[name]


def _create(name: BackendName) -> NumPyBackend | MLXBackend:
    match name:
        case "numpy":
            return NumPyBackend()
        case "mlx":  # optional dependency
            try:
                from axon._core.backend._mlx import MLXBackend
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError("MLX not found, install axon[mlx]") from e
            return MLXBackend()
        case "cupy":
            raise NotImplementedError("CuPy is not supported yet")
        case _:
            raise ValueError(f"backend {name!r}, expected 'numpy' or 'mlx'")
