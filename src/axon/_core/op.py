"""Op: base of primitives."""

from abc import ABC, abstractmethod


class Op[*In, Out](ABC):
    """One instance per call, later a graph node. Fields keep what backward needs."""

    def __call__(self, *xs: *In) -> Out:
        return self.forward(*xs)

    @abstractmethod
    def forward(self, *xs: *In) -> Out: ...

    def backward(self, g: Out, /) -> tuple[*In]:
        """One gradient per input, None for a constant. Tensor ops, for 2nd derivatives.

        Without backward, autodiff goes through the ops inside `forward`.
        """
        raise NotImplementedError(f"{type(self).__name__} has no backward")
