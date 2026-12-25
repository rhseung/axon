from helpers import make

from axon import f32
from axon._core.backend import Backend
from axon._core.shape import Axis


def test_same_value_in_a_new_tensor(backend: Backend) -> None:
    x = make(backend, [1, 2], f32, Axis("B", 2))
    y = x.detach()

    assert y is not x
    assert y.dtype is f32
    assert y.to_list() == [1, 2]
    assert repr(y.shape) == "(B=2,)"
