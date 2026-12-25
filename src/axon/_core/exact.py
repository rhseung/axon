"""Exact: int for axis defaults (`K = C // N`)."""

from typing import Self

from axon._core.shape import ShapeError


class Exact(int):
    """`//` with a remainder is a ShapeError, also in `2 * C // 3`.

    Not part of Axis: `T // 2` in a forward body rounds down as usual.
    """

    def __add__(self, other: int) -> Self:
        return type(self)(int(self) + other)

    def __sub__(self, other: int) -> Self:
        return type(self)(int(self) - other)

    def __rsub__(self, other: int) -> Self:
        return type(self)(other - int(self))

    def __mul__(self, other: int) -> Self:
        return type(self)(int(self) * other)

    __radd__ = __add__
    __rmul__ = __mul__

    def __floordiv__(self, other: int) -> Self:
        return self._divide(int(self), int(other))

    def __rfloordiv__(self, other: int) -> Self:
        return self._divide(int(other), int(self))

    def _divide(self, a: int, b: int) -> Self:
        if a % b:
            raise ShapeError(f"{a} % {b} != 0")
        return type(self)(a // b)
