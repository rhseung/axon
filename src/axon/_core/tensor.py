"""Tensor 와 연산자 dunder. 프리미티브 칸·메서드는 scripts/gen_prims.py 가 생성 영역에 써요.

- 타입: `Tensor[DT, *S]`. dtype 이 첫 인자, 나머지가 축 (`Tensor[f32, B, T, C]`).
- 축 이름은 `x.shape` 에 있어요: 축마다 Axis(이름 붙은 정수), 이름 없는 원본 데이터는 int.
  `x.sum(T)` 는 여기서 이름으로 위치를 찾아요 (축과 shape 규칙은 shape.py).
- 출력은 `Tensor[f32, B=32, D=784]` 다음 줄에 값.
- 불변이에요. `+=` 같은 제자리 연산은 막아요.
- 연산자: `+ - * / ** @`, 단항 `-`, 비교 `== != < <= > >=` 는 원소별 bool 마스크.
  전체 비교는 `x.equal(y)`, `x.allclose(y)` -> bool. Tensor 는 해시가 안 돼요.
- `bool(t)`, `if t:` 는 원소가 하나일 때만. 스칼라 결과는 0차원 Tensor, Python 값은 `.item()`
  으로만.
- Python 숫자는 들어오자마자 상대 텐서에 맞춘 dtype 의 0차원 Tensor 가 돼요. 그래서 프리미티브는
  Tensor 끼리만 구현해요.
- NumPy 와 바로 섞으면 오류 (`__array_ufunc__ = None`). 주고받기는
  `Tensor.from_numpy(a, f32)` / `t.to_numpy()`, `Tensor.from_list([[1, 2]], i64)` / `t.to_list()`.

연산자는 `+` 만 있어요. 나머지는 아직 구현 전이에요.
"""

from collections.abc import Sequence
from types import NotImplementedType
from typing import ClassVar, Never, TypeVar, overload

import numpy as np

from axon._core.backend import Array, backend_of, load
from axon._core.dtype import DType, Kind, promote_scalar
from axon._core.primitive import Primitive
from axon._core.shape import Shape

type Values = Sequence[float | Values]

# <gen_prims: slots>
add = Primitive()
mul = Primitive()
sum = Primitive()
# </gen_prims: slots>


class Tensor[DT: DType, *S]:
    """값(백엔드의 배열)에 dtype 과 축 이름을 붙여요. 만들 때는 `from_numpy` 나 `from_list` 로."""

    __slots__ = ("_data", "_dtype", "_shape")

    __hash__: ClassVar[None] = None

    # 없으면 `np.ones(2) + t` 를 NumPy 가 원소마다 t 를 더하는 object 배열로 만들어요
    __array_ufunc__ = None

    def __init__(self, data: Array, dtype: type[DT], shape: Shape) -> None:
        """연산이 결과를 감쌀 때 써요. data 의 dtype 과 크기는 부르는 쪽이 맞춰서 줘요."""
        self._data = data
        self._dtype = dtype
        self._shape = shape

    @property
    def dtype(self) -> type[DT]:
        return self._dtype

    @property
    def shape(self) -> Shape:
        return self._shape

    @staticmethod
    def from_numpy[D: DType, *A](a: np.ndarray, dtype: type[D]) -> Tensor[D, *A]:
        """복사해 와요. 축에는 이름이 없고, 이름은 Fn 에 들어갈 때 붙어요."""
        whole = np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_
        # 빈 리스트는 NumPy 가 f64 로 만들지만 버릴 소수점이 없어요
        if dtype.kind is not Kind.FLOAT and not whole and a.size:
            raise TypeError(
                f"{a.dtype} 배열로는 {dtype.name} 텐서를 만들 수 없어요. "
                f"소수점을 버리려면 실수로 만든 뒤 .astype({dtype.name}) 를 쓰세요"
            )
        return Tensor(load("numpy").from_numpy(a, dtype), dtype, Shape(a.shape))

    @staticmethod
    def from_list[D: DType, *A](values: Values, dtype: type[D]) -> Tensor[D, *A]:
        return Tensor.from_numpy(np.array(values), dtype)

    def to_numpy(self) -> np.ndarray:
        return backend_of(self._data).to_numpy(self._data)

    def to_list(self) -> Values:
        if not self._shape:
            raise ValueError("0차원 텐서는 리스트가 될 수 없어요. 값은 .item() 으로 꺼내세요")
        return self.to_numpy().tolist()

    def item(self) -> bool | int | float:
        if self._shape.size != 1:
            raise ValueError(f"원소가 하나일 때만 값을 꺼낼 수 있어요: {self._title()}")
        return self.to_numpy().item()

    def __bool__(self) -> bool:
        if self._shape.size != 1:
            raise ValueError(f"원소가 하나일 때만 참·거짓을 알 수 있어요: {self._title()}")
        return bool(self.item())

    # <gen_prims: operators>
    @overload
    def __add__(self, other: Tensor[DT, *S] | float, /) -> Tensor[DT, *S]: ...
    @overload  # (B, K) + (K,)
    def __add__[A, *R](self: Tensor[DT, A, *R], other: Tensor[DT, *R], /) -> Tensor[DT, A, *R]: ...
    @overload  # (K,) + (B, K)
    def __add__[A, *R](self: Tensor[DT, *R], other: Tensor[DT, A, *R], /) -> Tensor[DT, A, *R]: ...
    def __add__[*R, *O](self, other: Tensor[DT, *R] | float, /) -> Tensor[DT, *O]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else add.op()(self, lifted)

    def __radd__(self, other: float, /) -> Tensor[DT, *S]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else add.op()(lifted, self)

    def __iadd__(self, other: Never, /) -> Never:  # else Python runs x = x + y
        raise TypeError("Tensor is immutable")

    @overload
    def __mul__(self, other: Tensor[DT, *S] | float, /) -> Tensor[DT, *S]: ...
    @overload  # (B, K) * (K,)
    def __mul__[A, *R](self: Tensor[DT, A, *R], other: Tensor[DT, *R], /) -> Tensor[DT, A, *R]: ...
    @overload  # (K,) * (B, K)
    def __mul__[A, *R](self: Tensor[DT, *R], other: Tensor[DT, A, *R], /) -> Tensor[DT, A, *R]: ...
    def __mul__[*R, *O](self, other: Tensor[DT, *R] | float, /) -> Tensor[DT, *O]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else mul.op()(self, lifted)

    def __rmul__(self, other: float, /) -> Tensor[DT, *S]:
        lifted = self._lift(other)
        return NotImplemented if isinstance(lifted, NotImplementedType) else mul.op()(lifted, self)

    def __imul__(self, other: Never, /) -> Never:  # else Python runs x = x * y
        raise TypeError("Tensor is immutable")

    # </gen_prims: operators>

    # <gen_prims: methods>
    @overload
    def sum(self) -> Tensor[DT]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def sum[*O](self, axis: int | TypeVar, *, keep: bool = False) -> Tensor[DT, *O]: ...
    def sum[*O](self, axis: int | TypeVar | None = None, *, keep: bool = False) -> Tensor[DT, *O]:
        return sum.op(axis, keep=keep)(self)

    # </gen_prims: methods>

    def _lift[D: DType, *A](
        self, other: Tensor[D, *A] | float
    ) -> Tensor[D, *A] | Tensor[DType] | NotImplementedType:
        if isinstance(other, Tensor):
            return other
        if not isinstance(other, (bool, int, float)):
            return NotImplemented
        dtype = promote_scalar(self._dtype, other)
        if dtype.kind is Kind.INT and not -(2**dtype.digits) <= other < 2**dtype.digits:
            raise OverflowError(f"{other} does not fit in {dtype.name}")
        data = backend_of(self._data).from_numpy(np.asarray(other), dtype)
        return Tensor(data, dtype, Shape())

    def __repr__(self) -> str:
        values = np.array2string(self.to_numpy(), separator=", ", precision=4)
        return f"{self._title()}\n{values}"

    def _renamed[*A](self, shape: Shape) -> Tensor[DT, *A]:
        """값은 같고 축 이름만 다른 텐서. Fn 이 이름 없는 축에 이름을 붙일 때 써요."""
        return Tensor(self._data, self._dtype, shape)

    def _title(self) -> str:
        return f"Tensor[{', '.join([self._dtype.name, *map(str, self._shape)])}]"
