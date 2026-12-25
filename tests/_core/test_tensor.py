"""값, dtype, 축 이름이 같이 다니는지, 밖으로는 이름 있는 변환으로만 나가는지 봐요."""

import ml_dtypes
import numpy as np
import pytest

from axon import DType, Shape, Tensor, bf16, bool_, f32, i64
from axon._core.backend import Backend
from axon._core.shape import Axis


def wrap[D: DType, *S](
    backend: Backend, a: np.ndarray, dtype: type[D], shape: Shape
) -> Tensor[D, *S]:
    return Tensor(backend.from_numpy(a, dtype), dtype, shape)


def test_from_numpy_has_unnamed_axes() -> None:
    x = Tensor.from_numpy(np.ones((2, 3)), f32)
    assert x.dtype is f32
    assert repr(x.shape) == "(2, 3)"
    assert x.to_numpy().dtype == np.float32


def test_numpy_exchange_copies() -> None:
    a = np.ones(3, dtype=np.float32)
    x = Tensor.from_numpy(a, f32)
    a[0] = 9
    x.to_numpy()[1] = 9
    assert x.to_list() == [1, 1, 1]


def test_list_round_trip() -> None:
    x = Tensor.from_list([[1, 2], [3, 4]], i64)
    assert x.shape == (2, 2)
    assert x.to_list() == [[1, 2], [3, 4]]


@pytest.mark.parametrize(
    ("dtype", "kind"), [(bool_, bool), (i64, int), (f32, float), (bf16, float)]
)
def test_item_is_a_python_value(backend: Backend, dtype: type[DType], kind: type) -> None:
    x = wrap(backend, np.array(1), dtype, Shape())
    assert type(x.item()) is kind
    assert type(wrap(backend, np.array([1]), dtype, Shape((1,))).to_list()[0]) is kind


@pytest.mark.parametrize("dtype", [bool_, i64])
def test_floats_do_not_become_whole_numbers(dtype: type[DType]) -> None:
    for a in (np.array([1.7]), np.array([1.0]), np.array([1], dtype=ml_dtypes.bfloat16)):
        with pytest.raises(TypeError, match=rf"astype\({dtype.name}\)"):
            Tensor.from_numpy(a, dtype)
    with pytest.raises(TypeError):
        Tensor.from_list([1, 2.9], dtype)
    assert Tensor.from_numpy(np.array([1], dtype=np.uint8), dtype).to_list() == [1]
    assert Tensor.from_list([], dtype).to_list() == []


def test_whole_numbers_become_floats() -> None:
    assert Tensor.from_list([1, 2], f32).to_list() == [1.0, 2.0]


def test_only_one_element_becomes_a_value() -> None:
    assert Tensor.from_list([[2.5]], f32).item() == 2.5
    assert not Tensor.from_list([0], i64)
    x = Tensor.from_list([1, 2], i64)
    with pytest.raises(ValueError, match=r"\(2,\), expected 1 element"):
        x.item()
    with pytest.raises(ValueError, match=r"\(2,\), expected 1 element"):
        bool(x)
    with pytest.raises(ValueError, match="item"):
        Tensor.from_numpy(np.array(1), i64).to_list()


def test_repr(backend: Backend) -> None:
    shape = Shape((Axis("B", 2), Axis("D", 3)))
    x = wrap(backend, np.array([[0.5, 1, 2], [3, 4, 5]]), f32, shape)
    assert repr(x) == "Tensor[f32, B=2, D=3]\n[[0.5, 1. , 2. ],\n [3. , 4. , 5. ]]"
    assert repr(Tensor.from_numpy(np.array(3), i64)) == "Tensor[i64]\n3"
    assert repr(Tensor.from_list([0.5], bf16)) == "Tensor[bf16, 1]\n[0.5]"


def test_does_not_mix_with_numpy() -> None:
    with pytest.raises(TypeError, match="does not support ufuncs"):
        np.add(np.ones(2), Tensor.from_list([1.0, 2.0], f32))  # ty: ignore[no-matching-overload]


def test_not_hashable() -> None:
    with pytest.raises(TypeError, match="unhashable"):
        hash(Tensor.from_list([1], i64))
