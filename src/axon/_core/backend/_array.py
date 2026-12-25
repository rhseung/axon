"""Array: what every backend's array has."""

from types import EllipsisType, ModuleType
from typing import Protocol, Self

type Index = int | slice | EllipsisType | None


class Array(Protocol):
    """What np.ndarray and mx.array share. Compute with `backend.xp`, not operators."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> object: ...
    def __array_namespace__(self) -> ModuleType: ...
    def __getitem__(self, key: Index | tuple[Index, ...], /) -> Self: ...
