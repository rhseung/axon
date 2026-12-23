"""Backend: 배열의 __array_namespace__() (Array API 표준) 로 계산하고, 표준 밖 차이만 여기 둬요."""

from axon._core.backend._array import Array
from axon._core.backend._backend_of import backend_of
from axon._core.backend._base import Backend, DTypeName
from axon._core.backend._load import BackendName, load

__all__ = ["Array", "Backend", "BackendName", "DTypeName", "backend_of", "load"]
