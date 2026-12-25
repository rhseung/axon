"""Reduction: axes and shapes of `x.sum(K)`."""

from dataclasses import dataclass
from math import prod

from axon._core.shape import Shape


@dataclass(frozen=True, slots=True)
class Reduction:
    axes: tuple[int, ...]
    kept: Shape  # (B, K) -> (B, 1)
    out: Shape  # `kept`, or (B,)
    count: int  # K

    @staticmethod
    def of(shape: Shape, axis: int | None, *, keep: bool) -> Reduction:
        """All axes if `axis` is None."""
        every = tuple(range(len(shape)))
        axes = every if axis is None else (shape.position(axis),)

        kept = Shape(1 if i in axes else shape[i] for i in every)
        left = Shape(shape[i] for i in every if i not in axes)

        return Reduction(axes, kept, kept if keep else left, prod(shape[i] for i in axes))
