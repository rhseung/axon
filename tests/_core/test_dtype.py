"""dtype 승격이 설계의 표와 맞는지, 순서와 묶는 방법에 상관없는지 봐요."""

from itertools import product
from typing import get_args

import ml_dtypes
import numpy as np
import pytest

from axon import DType, bf16, bool_, f16, f32, f64, i32, i64
from axon._core.dtype import DTYPES, DTypeName, promote, promote_scalar

type DT = type[DType]


def join(a: DT | None, b: DT | None) -> DT | None:
    """promote 와 같지만 오류를 None 으로 바꿔요. None 은 무엇과 섞어도 None."""
    if a is None or b is None:
        return None
    try:
        return promote(a, b)
    except TypeError:
        return None


def test_names_match_the_literal() -> None:
    assert tuple(d.name for d in DTYPES) == get_args(DTypeName.__value__)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (i32, i64, i64),
        (f16, f32, f32),
        (bf16, f32, f32),
        (f32, f64, f64),
        (f16, bf16, f32),  # 서로를 담지 못해서 둘 다 담는 f32
    ],
)
def test_promote_same_kind(a: DT, b: DT, expected: DT) -> None:
    assert promote(a, b) is expected


@pytest.mark.parametrize("a", DTYPES)
def test_promote_with_self_and_bool(a: DT) -> None:
    assert promote(a, a) is a
    assert promote(bool_, a) is a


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
    assert (dtype.digits, dtype.exp) == (info.nmant + 1, info.nexp)  # 맨 앞 1 은 저장하지 않아요


@pytest.mark.parametrize(
    ("dtype", "number"),
    [(bool_, True), (i32, True), (i32, 1), (i64, 1), (f16, True), (bf16, 1), (f32, 1.0), (f64, 1)],
)
def test_scalar_follows_tensor(dtype: DT, number: float) -> None:
    assert promote_scalar(dtype, number) is dtype


@pytest.mark.parametrize(("number", "expected"), [(True, bool_), (1, i64), (1.0, f32)])
def test_bool_tensor_counts_as_zero_and_one(number: float, expected: DT) -> None:
    assert promote_scalar(bool_, number) is expected


@pytest.mark.parametrize("dtype", [i32, i64])
def test_int_tensor_and_float_scalar_do_not_mix(dtype: DT) -> None:
    with pytest.raises(TypeError, match=r"astype\(f32\)"):
        promote_scalar(dtype, 1.5)
