"""Exact: 파생 축(`K = C // N`)을 계산할 때만 쓰는 정수."""

from typing import Self

from axon._core.shape import ShapeError


class Exact(int):
    """`//` 가 나누어떨어지지 않으면 내림하지 않고 ShapeError 를 내요.

    `2 * C // 3` 처럼 곱한 다음에 나눠도 잡도록 `+ - *` 의 결과도 Exact 예요. Axis 자체를 이렇게
    만들지 않은 건, forward 본문의 `T // 2` 는 보통 정수 계산처럼 내림해야 해서예요.
    """

    def __add__(self, other: int) -> Self:
        return type(self)(int(self) + other)

    def __sub__(self, other: int) -> Self:
        return type(self)(int(self) - other)

    def __rsub__(self, other: int) -> Self:
        return type(self)(other - int(self))

    def __mul__(self, other: int) -> Self:
        return type(self)(int(self) * other)

    __radd__ = __add__
    __rmul__ = __mul__

    def __floordiv__(self, other: int) -> Self:
        return self._divide(int(self), int(other))

    def __rfloordiv__(self, other: int) -> Self:
        return self._divide(int(other), int(self))

    def _divide(self, a: int, b: int) -> Self:
        if a % b:
            raise ShapeError(f"{a} 은(는) {b} (으)로 나누어떨어지지 않아요")
        return type(self)(a // b)
