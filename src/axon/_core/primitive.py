"""Primitive: slot for one Op."""

from axon._core.op import Op


class Primitive[*In, Out]:
    """Tensor calls the slot, `ops/__init__.py` fills it. Avoids a tensor <-> ops import cycle."""

    op: type[Op[*In, Out]]

    def __call__(self, *xs: *In) -> Out:
        return self.op().forward(*xs)  # one instance per call, later a graph node
