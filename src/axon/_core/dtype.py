"""DType and promotion: the smallest dtype that holds both, or an error.

bool -> i32 -> i64
bool -> f16, bf16 -> f32 -> f64
"""

import builtins
from enum import IntEnum
from typing import ClassVar


class Kind(IntEnum):  # BOOL < INT < FLOAT
    BOOL = 0
    INT = 1
    FLOAT = 2


class DType:
    """Used as a class, never instantiated: `Tensor[f32, B]`, `x.astype(f32)`."""

    name: ClassVar[str]
    kind: ClassVar[Kind]
    digits: ClassVar[int]  # significant bits, without the sign
    exp: ClassVar[int]  # exponent bits

    def __init_subclass__(cls, *, kind: Kind | None = None, digits: int = 0, exp: int = 0) -> None:
        cls.name = cls.__name__
        cls.digits, cls.exp = digits, exp
        if kind is not None:  # else from the parent
            cls.kind = kind


# only bounds, for ty: `def exp[F: floating](self: Tensor[F, *S])`
class number(DType): ...


class integer(number, kind=Kind.INT): ...


class floating(number, kind=Kind.FLOAT): ...


class bool(DType, kind=Kind.BOOL, digits=1): ...


class i32(integer, digits=31): ...


class i64(integer, digits=63): ...


class f16(floating, digits=11, exp=5): ...


class bf16(floating, digits=8, exp=8): ...


class f32(floating, digits=24, exp=8): ...


class f64(floating, digits=53, exp=11): ...


# smallest first, promote takes the first that fits
DTYPES: tuple[type[DType], ...] = (bool, i32, i64, f16, bf16, f32, f64)


def require_dtype(dtype: type[object]) -> None:
    """Also catches the builtin: `x.astype(bool)`."""
    if dtype not in DTYPES:
        hint = ", use ax.bool" if dtype is builtins.bool else ""
        raise TypeError(f"{dtype.__name__} is not a dtype{hint}")


def fits(a: type[DType], b: type[DType]) -> builtins.bool:
    """Can b hold every value of a?"""
    if a is bool:
        return True
    return a.kind == b.kind and a.digits <= b.digits and a.exp <= b.exp


def promote(a: type[DType], b: type[DType], op: str = "and") -> type[DType]:
    for d in DTYPES:
        if fits(a, d) and fits(b, d):
            return d
    # only int with float gets here
    whole, to = (b, a) if a.kind is Kind.FLOAT else (a, b)
    raise TypeError(f"{a.name} {op} {b.name}: use .astype({to.name}) on {whole.name}")


def promote_scalar(a: type[DType], number: builtins.bool | int | float) -> type[DType]:
    """f16 + 1.0 -> f16, bool + 1 -> i64, bool + 1.0 -> f32, i64 + 1.5 -> error"""
    # bool first, it is a subclass of int
    b = bool if isinstance(number, builtins.bool) else i64 if isinstance(number, int) else f32
    if b.kind <= a.kind:
        return a
    return promote(a, b)


def require_float(dtype: type[DType], op: str) -> None:
    if dtype.kind is not Kind.FLOAT:
        raise TypeError(f"{op} of {dtype.name}: use .astype(f32)")
