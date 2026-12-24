"""DType, 승격 규칙, 약한 스칼라 규칙.

규칙은 우리가 갖고, 백엔드는 정해진 dtype 으로 계산만 해요.
백엔드와는 이름(`f32.name`)으로만 만나요.

- 목록: `bool_`, `i32`, `i64`, `f16`, `bf16`, `f32`, `f64`. 기본은 `f32`.
  만들 때 항상 dtype 을 명시해서 백엔드 기본값(NumPy f64, MLX f32)이 끼어들지 않아요.
- dtype 은 클래스 자체예요. 타입 인자(`Tensor[f32, B, K]`)와 값(`x.astype(f32)`) 양쪽에 써요.
- 승격: 두 dtype 을 모두 담을 수 있는 것 중 가장 작은 것 (최소 상계). 없으면 오류예요.

            ┌─ i32 ── i64
    bool_ ──┤
            │   ┌─ f16 ──┐
            └───┤        ├─ f32 ── f64
                └─ bf16 ─┘

- 약한 Python 숫자: 종류가 텐서 이하면 텐서 dtype 을 따라요 (`x + 1.0`, `i + 1`).
  넘으면 숫자를 기본 dtype(int 는 i64, float 는 f32)으로 보고 승격해요.
  그래서 `bool_ + 1 -> i64`, `bool_ + 1.0 -> f32` 이고 `i64 + 1.5` 는 오류예요.
  Tensor 는 숫자를 받자마자 이 규칙으로 dtype 을 정해서, 약하다는 표시를 들고 다니지 않아요.
- `i64 / i64 -> f32` 와 `bool_ - bool_` 오류는 승격이 아니라 연산의 성질이라 `Div`, `Sub` 에 둬요.
- bf16 은 ml-dtypes 로 세 백엔드에서 같은 이름. Metal 에서 f64 는 몰래 CPU 로 돌리지 않고 오류.
"""

from typing import ClassVar, Literal, cast

type DTypeName = Literal["bool_", "i32", "i64", "f16", "bf16", "f32", "f64"]
type Kind = Literal["bool", "int", "float"]


class DType:
    """dtype 의 바탕 클래스. 인스턴스는 만들지 않고 클래스를 그대로 써요.

    하위 클래스를 선언할 때마다 `__init_subclass__` 가 불려서, 선언한 줄의 값을 클래스에 적어요.
    """

    name: ClassVar[DTypeName]
    kind: ClassVar[Kind]
    digits: ClassVar[int]  # 유효 숫자 비트 수 (정수는 부호를 뺀 비트 수)
    exp: ClassVar[int]  # 지수 비트 수. 클수록 표현 범위가 넓어요

    def __init_subclass__(cls, *, kind: Kind, digits: int, exp: int = 0) -> None:
        # __name__ 의 타입은 그냥 str 이라 cast 해요. 이름이 목록과 맞는지는 테스트가 봐요
        cls.name = cast(DTypeName, cls.__name__)
        cls.kind, cls.digits, cls.exp = kind, digits, exp


class bool_(DType, kind="bool", digits=1): ...


class i32(DType, kind="int", digits=31): ...


class i64(DType, kind="int", digits=63): ...


class f16(DType, kind="float", digits=11, exp=5): ...


class bf16(DType, kind="float", digits=8, exp=8): ...


class f32(DType, kind="float", digits=24, exp=8): ...


class f64(DType, kind="float", digits=53, exp=11): ...


# 작은 것부터. promote 가 앞에서부터 찾으니 순서가 곧 "가장 작은 것" 이에요.
DTYPES: tuple[type[DType], ...] = (bool_, i32, i64, f16, bf16, f32, f64)
KINDS = ("bool", "int", "float")


def fits(a: type[DType], b: type[DType]) -> bool:
    """a 의 값을 b 에 그대로 담을 수 있나요? (그림에서 a 가 b 의 왼쪽이거나 같아요)"""
    if a is bool_:
        return True
    return a.kind == b.kind and a.digits <= b.digits and a.exp <= b.exp


def promote(a: type[DType], b: type[DType]) -> type[DType]:
    """두 텐서를 섞은 결과 dtype: 둘 다 담을 수 있는 것 중 가장 작은 것."""
    for d in DTYPES:
        if fits(a, d) and fits(b, d):
            return d
    # 만나는 곳이 없는 건 정수와 실수뿐이에요
    to = a if a.kind == "float" else b
    raise TypeError(
        f"{a.name} 와 {b.name} 는 섞을 수 없어요. 정수 텐서를 먼저 바꿔 주세요: .astype({to.name})"
    )


def promote_scalar(a: type[DType], number: bool | int | float) -> type[DType]:
    """텐서와 Python 숫자를 섞은 결과 dtype. 숫자의 종류가 텐서 이하면 텐서 dtype 그대로."""
    # Python 에서 bool 은 int 의 하위 클래스라 먼저 봐요
    b = bool_ if isinstance(number, bool) else i64 if isinstance(number, int) else f32
    if KINDS.index(b.kind) <= KINDS.index(a.kind):
        return a
    return promote(a, b)
