from itertools import product

import ml_dtypes
import numpy as np
import pytest

import axon as ax
from axon import DType, bf16, f16, f32, f64, i32, i64
from axon._core.dtype import DTYPES, promote, promote_scalar

type DT = type[DType]


def join(a: DT | None, b: DT | None) -> DT | None:
    """promote, with None for an error."""
    if a is None or b is None:
        return None
    try:
        return promote(a, b)
    except TypeError:
        return None


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (i32, i64, i64),
        (f16, f32, f32),
        (bf16, f32, f32),
        (f32, f64, f64),
        (f16, bf16, f32),
    ],
)
def test_promote_same_kind(a: DT, b: DT, expected: DT) -> None:
    assert promote(a, b) is expected


@pytest.mark.parametrize("a", DTYPES)
def test_promote_with_self_and_bool(a: DT) -> None:
    assert promote(a, a) is a
    assert promote(ax.bool, a) is a


@pytest.mark.parametrize(("a", "b"), list(product([i32, i64], [f16, bf16, f32, f64])))
def test_int_and_float_do_not_mix(a: DT, b: DT) -> None:
    for pair in [(a, b), (b, a)]:
        with pytest.raises(TypeError, match=rf"astype\({b.name}\)"):
            promote(*pair)


def test_promote_is_commutative() -> None:
    for a, b in product(DTYPES, repeat=2):
        assert join(a, b) is join(b, a)


def test_promote_is_associative() -> None:
    for a, b, c in product(DTYPES, repeat=3):
        assert join(join(a, b), c) is join(a, join(b, c))


@pytest.mark.parametrize(
    ("dtype", "real"),
    [(f16, np.float16), (bf16, ml_dtypes.bfloat16), (f32, np.float32), (f64, np.float64)],
)
def test_digits_and_exp_match_real_formats(dtype: DT, real: type) -> None:
    info = ml_dtypes.finfo(real)
    assert (dtype.digits, dtype.exp) == (info.nmant + 1, info.nexp)  # + the implicit leading 1


@pytest.mark.parametrize(
    ("dtype", "number"),
    [
        (ax.bool, True),
        (i32, True),
        (i32, 1),
        (i64, 1),
        (f16, True),
        (bf16, 1),
        (f32, 1.0),
        (f64, 1),
    ],
)
def test_scalar_follows_tensor(dtype: DT, number: float) -> None:
    assert promote_scalar(dtype, number) is dtype


@pytest.mark.parametrize(("number", "expected"), [(True, ax.bool), (1, i64), (1.0, f32)])
def test_bool_tensor_counts_as_zero_and_one(number: float, expected: DT) -> None:
    assert promote_scalar(ax.bool, number) is expected


@pytest.mark.parametrize("dtype", [i32, i64])
def test_int_tensor_and_float_scalar_do_not_mix(dtype: DT) -> None:
    with pytest.raises(TypeError, match=r"astype\(f32\)"):
        promote_scalar(dtype, 1.5)


def test_import_star_keeps_builtin_bool() -> None:
    names: dict[str, object] = {}
    exec("from axon import *", names)
    assert "bool" not in names
    assert ax.bool.name == "bool"


def test_not_a_dtype() -> None:
    x = ax.Tensor.from_list([1.0], f32)

    with pytest.raises(TypeError, match=r"^bool is not a dtype, use ax\.bool$"):
        x.astype(bool)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match=r"^floating is not a dtype$"):
        x.astype(ax.floating)
    with pytest.raises(TypeError, match=r"^bool is not a dtype, use ax\.bool$"):
        ax.Tensor.from_list([True], bool)  # ty: ignore[invalid-argument-type]
