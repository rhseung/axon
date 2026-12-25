"""DType and promotion: the smallest dtype that holds both, or an error.

bool -> i32 -> i64
bool -> f16, bf16 -> f32 -> f64
"""

import builtins
from typing import ClassVar


class DType:
    """Used as a class, never instantiated: `Tensor[f32, B]`, `x.astype(f32)`."""

    name: ClassVar[str]
    digits: ClassVar[int]  # significant bits, without the sign
    exp: ClassVar[int]  # exponent bits

    def __init_subclass__(cls, *, digits: int = 0, exp: int = 0) -> None:
        cls.name = cls.__name__
        cls.digits, cls.exp = digits, exp


# groups: `def exp[F: floating](self: Tensor[F, *S])`, `issubclass(f32, floating)`
class number(DType): ...


class integer(number): ...


class floating(number): ...


class bool(DType, digits=1): ...


class i32(integer, digits=31): ...


class i64(integer, digits=63): ...


class f16(floating, digits=11, exp=5): ...


class bf16(floating, digits=8, exp=8): ...


class f32(floating, digits=24, exp=8): ...


class f64(floating, digits=53, exp=11): ...


# smallest first, promote takes the first that fits
DTYPES: tuple[type[DType], ...] = (bool, i32, i64, f16, bf16, f32, f64)


def fits(a: type[DType], b: type[DType]) -> builtins.bool:
    """Can b hold every value of a?"""
    if a is bool:
        return True

    group = floating if issubclass(a, floating) else integer
    return issubclass(b, group) and a.digits <= b.digits and a.exp <= b.exp


def promote(a: type[DType], b: type[DType], op: str = "and") -> type[DType]:
    for d in DTYPES:
        if fits(a, d) and fits(b, d):
            return d

    # only int with float gets here
    whole, to = (b, a) if issubclass(a, floating) else (a, b)
    raise TypeError(f"{a.name} {op} {b.name}: use .astype({to.name}) on {whole.name}")


def promote_scalar(a: type[DType], number: builtins.bool | int | float) -> type[DType]:
    """f16 + 1.0 -> f16, bool + 1 -> i64, bool + 1.0 -> f32, i64 + 1.5 -> error"""
    if issubclass(a, floating) or isinstance(number, builtins.bool):
        return a
    if isinstance(number, int):
        return a if issubclass(a, integer) else i64

    return promote(a, f32)


def require_dtype(dtype: type[object]) -> None:
    """Also catches the builtin: `x.astype(bool)`."""
    if dtype not in DTYPES:
        hint = ", use ax.bool" if dtype is builtins.bool else ""
        raise TypeError(f"{dtype.__name__} is not a dtype{hint}")


def require_floating(dtype: type[DType], op: str) -> None:
    if not issubclass(dtype, floating):
        raise TypeError(f"{op} of {dtype.name}: use .astype(f32)")


def require_integer(dtype: type[DType], arg: str) -> None:
    """`arg` is op and argument: `take: idx`."""
    if not issubclass(dtype, integer):
        raise TypeError(f"{arg} {dtype.name}, expected i32 or i64")


def require_bool(dtype: type[DType], arg: str) -> None:
    if dtype is not bool:
        raise TypeError(f"{arg} {dtype.name}, expected bool")
