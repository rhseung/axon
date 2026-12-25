"""Axis, Shape.

- 축은 Fn 클래스의 타입 매개변수예요: `class MLP[C, F = 4 * C](ax.Fn)`.
- `MLP[768]` 처럼 크기를 주면 축이 크기를 가진 하위 클래스가 만들어져요 (같은 크기면 같은 클래스).
- 파생 축(`F = 4 * C`, `K = C // N`)은 클래스 머리의 기본값으로 계산해요.
  나누어떨어지지 않으면 ShapeError.
- `forward[B, T]` 의 축은 호출할 때 입력 텐서의 축에 묶여요 (부른 쪽 이름이 이어져요).
- Axis 는 이름이 붙은 정수예요. 이름 없는 축은 그냥 int 예요 (`Tensor.from_numpy` 의 결과).
- 축 찾기는 이름으로 하고, 같은 이름이 두 번이면 오류예요 (`(C, C)` 가중치에서 `sum(C)`).
  위치(`-1`)는 허용. 크기가 같은 다른 축은 `forward[B, T, S = T]` 처럼 이름을 나눠요.
- 힌트에 이름이 있는 자리에 크기는 같고 이름이 다른 축이 오면 오류 (`Linear[C, C]` 에 F=16 축).
- 이름 broadcasting: 오른쪽 끝부터 이름을 맞추고, 빈 자리와 이름 없는 1(`One`)만 늘어나요.
- Shape 는 tuple 하위 클래스. `shape[0]`, `shape[T]` 둘 다 되고, 원소 수는 `shape.size`.

크기를 묶는 일은 binding.py 와 fn.py 가 해요.
"""

from itertools import zip_longest
from math import prod
from typing import Self, SupportsIndex, overload


class ShapeError(ValueError): ...


class Axis(int):
    """`D=784`. 계산에는 정수 그대로 쓰여요 (`C // N`, `K**0.5`). 결과는 이름 없는 int 예요.

    `==` 는 Axis 끼리면 이름과 크기를, 그냥 숫자와는 크기만 봐요. 그래서 `B == 32` 이고
    `32 == T` 여도 `B == T` 는 아니에요. dict 나 캐시의 키로 쓸 때는 (이름, 크기) 를 넣어요.
    """

    name: str

    def __new__(cls, name: str, size: int) -> Self:
        self = super().__new__(cls, size)
        self.name = name
        return self

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Axis) and self.name != other.name:
            return False
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        return not self == other  # int 에 __ne__ 가 따로 있어서, 안 쓰면 크기만 비교해요

    __hash__ = int.__hash__  # __eq__ 를 쓰면 해시가 사라져요. 32 와 같으니 해시도 32 와 같아야 해요

    def __getnewargs__(self) -> tuple[str, int]:  # ty: ignore[incompatible-method-override]
        # int 의 것은 크기만 넘겨서 copy 와 pickle 이 이름을 못 받고 실패해요
        return self.name, int(self)

    def __repr__(self) -> str:
        return f"{self.name}={int(self)}"


class Shape(tuple[int, ...]):
    """축마다 Axis 하나. 이름 없는 축은 int 예요."""

    @property
    def size(self) -> int:
        return prod(self)

    def position(self, axis: int) -> int:
        """축이 몇 번째인지 0 이상의 번호로 돌려줘요. Axis 는 이름으로, int 는 위치로 찾아요."""
        if not isinstance(axis, Axis):
            if not -len(self) <= axis < len(self):
                raise ShapeError(f"index {axis} out of range: {self}")
            return axis % len(self)
        # tuple.index 는 == 로 찾아서 크기만 같은 이름 없는 축도 골라요
        found = [i for i, a in enumerate(self) if isinstance(a, Axis) and a.name == axis.name]
        if not found:
            raise ShapeError(f"{axis.name} not in {self}")
        if len(found) > 1:
            raise ShapeError(f"{axis.name} is ambiguous in {self}, use an index")
        if self[found[0]] != axis:
            raise ShapeError(f"{axis} not in {self}")
        return found[0]

    @overload
    def __getitem__(self, key: SupportsIndex, /) -> int: ...
    @overload
    def __getitem__(self, key: slice, /) -> Shape: ...
    def __getitem__(self, key: SupportsIndex | slice, /) -> int | Shape:
        if isinstance(key, slice):
            return Shape(super().__getitem__(key))
        # Axis 도 정수라 그대로 넘기면 `shape[T]` 가 T 의 크기 번째 축이 돼요
        return super().__getitem__(self.position(key) if isinstance(key, Axis) else key)


def broadcast(a: Shape, b: Shape, op: str = "and") -> Shape:
    """원소별 연산의 결과 shape. 오른쪽 끝부터 한 쌍씩 맞춰요.

    - 빈 자리와 이름 없는 1 은 상대 축을 따라 늘어나요. 이름 있는 축은 1 이어도 안 늘어나요.
    - 이름 없는 축이 크기가 같은 이름 있는 축을 만나면 그 이름을 물려받아요.
    - 나머지는 이름과 크기가 같아야 해요. 다르면 두 shape 와 어긋난 쌍을 적은 ShapeError.
    """
    axes: list[int] = []
    # 빈 자리도 늘어나는 축이라 이름 없는 1 로 채워요. 남은 규칙은 한 쌍에 대한 것뿐이에요
    for i, (x, y) in enumerate(zip_longest(reversed(a), reversed(b), fillvalue=1)):
        if _expands(x):
            axes.append(y)
        elif _expands(y):
            axes.append(x)
        elif x == y:  # 한쪽만 이름이 있어도 같다고 나와서, 이름 있는 쪽을 골라요
            axes.append(x if isinstance(x, Axis) else y)
        else:
            raise _cannot_broadcast(a, b, op, max(len(a), len(b)) - 1 - i)
    return Shape(reversed(axes))


def _cannot_broadcast(a: Shape, b: Shape, op: str, axis: int) -> ShapeError:
    """One line for editors. The note under it shows only in a traceback.

    cannot broadcast (B, T, C) + (B, C) as (1, B, C), axis 1: T != B
      (B, T, C)
    + (1, B, C)
          ^ T != B
    """
    ndim = max(len(a), len(b))
    x, y = (Shape((1,) * (ndim - len(s)) + s) for s in (a, b))
    left, right = (f"{s}" if s == full else f"{s} as {full}" for s, full in ((a, x), (b, y)))
    pair = f"{x[axis]} != {y[axis]}"
    error = ShapeError(f"cannot broadcast {left} {op} {right}, axis {axis}: {pair}")

    widths = [max(len(str(p)), len(str(q))) for p, q in zip(x, y, strict=True)]
    top, bottom = (
        f"({', '.join(str(p).rjust(w) for p, w in zip(s, widths, strict=True))})" for s in (x, y)
    )
    margin = " " * (len(op) + 1)
    caret = " " * (sum(widths[: axis + 1]) + 2 * axis) + "^"
    error.add_note(f"{margin}{top}\n{op} {bottom}\n{margin}{caret} {pair}")
    return error


def _expands(axis: int) -> bool:
    return axis == 1 and not isinstance(axis, Axis)
