"""Primitive: slot for one Op."""

from collections.abc import Callable

from axon._core.op import Op


class Primitive[**P, *In, Out]:
    """Tensor calls the slot, `ops/__init__.py` fills it. Avoids a tensor <-> ops import cycle."""

    op: Callable[P, Op[*In, Out]]  # one instance per call, later a graph node
