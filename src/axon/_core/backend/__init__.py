"""Backends: math is Array API (`backend.xp`), only the differences live here."""

from axon._core.backend._array import Array
from axon._core.backend._backend_of import backend_of
from axon._core.backend._base import Backend
from axon._core.backend._load import BackendName, load
from axon._core.backend._namespace import Axes, Namespace

__all__ = [
    "Array",
    "Axes",
    "Backend",
    "BackendName",
    "Namespace",
    "backend_of",
    "load",
]
