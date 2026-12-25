"""Axis, Shape, broadcast."""

from itertools import zip_longest
from math import prod
from typing import Self, SupportsIndex, overload

from axon._core.aligned import aligned


class ShapeError(ValueError): ...


class Axis(int):
    """`D=784`. Math gives a plain int.

    B == 32 and 32 == T, but B != T. So a dict key must be (name, size).
    """

    name: str

    def __new__(cls, name: str, size: int) -> Self:
        self = super().__new__(cls, size)
        self.name = name
        return self

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Axis) and self.name != other.name:
            return False
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        return not self == other  # int has its own __ne__

    __hash__ = int.__hash__  # __eq__ removes it. B == 32, so same hash

    def __getnewargs__(self) -> tuple[str, int]:  # ty: ignore[incompatible-method-override]
        # for copy and pickle, int's passes only the size
        return self.name, int(self)

    def __repr__(self) -> str:
        return f"{self.name}={int(self)}"


class Shape(tuple[int, ...]):
    """(B=32, 784): an Axis, or an int if it has no name."""

    @property
    def size(self) -> int:
        return prod(self)

    def position(self, axis: int) -> int:
        """T -> index by name, -1 -> index from the end."""
        if not isinstance(axis, Axis):
            if not -len(self) <= axis < len(self):
                raise ShapeError(f"index {axis} out of range: {self}")
            return axis % len(self)
        # not tuple.index: T=8 == 8, so it would pick an unnamed 8
        found = [i for i, a in enumerate(self) if isinstance(a, Axis) and a.name == axis.name]
        if not found:
            raise ShapeError(f"{axis.name} not in {self}")
        if len(found) > 1:
            raise ShapeError(f"{axis.name} is ambiguous in {self}, use an index")
        if self[found[0]] != axis:
            raise ShapeError(f"{axis} not in {self}")
        return found[0]

    @overload
    def __getitem__(self, key: SupportsIndex, /) -> int: ...
    @overload
    def __getitem__(self, key: slice, /) -> Shape: ...
    def __getitem__(self, key: SupportsIndex | slice, /) -> int | Shape:
        if isinstance(key, slice):
            return Shape(super().__getitem__(key))
        # Axis is an int: without position, shape[T=8] is shape[8]
        return super().__getitem__(self.position(key) if isinstance(key, Axis) else key)


def broadcast(a: Shape, b: Shape, op: str = "and") -> Shape:
    """(B, K) + (K,) -> (B, K), (B, K) + (1, 10) -> (B, K). A named axis never expands, even T=1."""
    axes: list[int] = []
    for i, (x, y) in enumerate(zip_longest(reversed(a), reversed(b), fillvalue=1)):
        if _expands(x):
            axes.append(y)
        elif _expands(y):
            axes.append(x)
        elif x == y:  # K=10 == 10, keep the name
            axes.append(x if isinstance(x, Axis) else y)
        else:
            raise _cannot_broadcast(a, b, op, max(len(a), len(b)) - 1 - i)
    return Shape(reversed(axes))


def _cannot_broadcast(a: Shape, b: Shape, op: str, axis: int) -> ShapeError:
    """One line for editors. The drawing is a note, shown only in a traceback."""
    ndim = max(len(a), len(b))
    x, y = (Shape((1,) * (ndim - len(s)) + s) for s in (a, b))
    left, right = (f"{s}" if s == full else f"{s} as {full}" for s, full in ((a, x), (b, y)))
    error = ShapeError(f"cannot broadcast {left} {op} {right}, axis {axis}: {x[axis]} != {y[axis]}")
    error.add_note(aligned(op, x, y, axis=axis))
    return error


def _expands(axis: int) -> bool:
    return axis == 1 and not isinstance(axis, Axis)
