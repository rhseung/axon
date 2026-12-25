"""Binding: what each type parameter (B, D, *S) is bound to."""

from annotationlib import Format
from collections.abc import Iterable, Iterator, Mapping
from types import CellType, FunctionType
from typing import Protocol, TypeGuard, TypeIs, TypeVar, TypeVarTuple, Unpack

from axon._core.dtype import DType
from axon._core.exact import Exact
from axon._core.shape import Axis, Shape, ShapeError
from axon._core.tensor import Tensor

type Param = TypeVar | TypeVarTuple
type Slot = int | type[DType]  # B, 3, f32
type Slots = tuple[Slot, ...]


class TensorHint(Protocol):  # Tensor[f32, B, *S]
    __args__: tuple[object, ...]


class StarHint(Protocol):  # *S
    __args__: tuple[TypeVarTuple]


class Binding:
    """{DT: (f32,), B: (B=32,), *S: (T=8, C=16)}"""

    def __init__(self, found: Mapping[Param, Slots]) -> None:
        self.found: dict[Param, Slots] = dict(found)

    def match(self, hint: object, x: object, where: str) -> None:
        """Check x against the hint and bind new parameters. Names come later, in `fill`."""
        if isinstance(hint, str):
            raise TypeError(
                f"{where} hint is a string, remove the quotes or the annotations import"
            )
        if not _is_tensor(hint):
            return
        if not isinstance(x, Tensor):
            raise TypeError(f"{where} {type(x).__name__}, expected Tensor")
        before = dict(self.found)
        if not _same_length(hint, x):
            raise ShapeError(f"{where} {x.shape}, expected {_shape(hint, before)}")
        for param, part in _split(hint, x):
            known = self.found.get(param, part) if _is_param(param) else (param,)
            if len(known) != len(part) or any(k != p for k, p in zip(known, part, strict=True)):
                if part and isinstance(part[0], type):
                    raise TypeError(f"{where} {_show(part)}, expected {_show(known)}")
                raise ShapeError(f"{where} {x.shape}, expected {_shape(hint, before)}")
            if _is_param(param):
                # keep the named one, so argument order doesn't matter
                self.found[param] = tuple(
                    k if isinstance(k, Axis) else p for k, p in zip(known, part, strict=True)
                )

    def fill(self, params: Iterable[object]) -> None:
        """Name unnamed axes, compute defaults (`K = C // N`)."""
        for param in params:
            if not isinstance(param, TypeVar):
                continue  # *S has no name per axis
            if param in self.found:
                (value,) = self.found[param]
            elif param.evaluate_default is not None:
                value = self._default(param)
            else:
                continue
            if isinstance(value, int) and not isinstance(value, Axis):
                value = Axis(param.__name__, value)
            self.found[param] = (value,)

    def attach(self, hint: object, x: object) -> object:
        """x with its unnamed axes named. After `match` and `fill`."""
        if not _is_tensor(hint) or not isinstance(x, Tensor):
            return x
        if all(isinstance(a, Axis) for a in x.shape):
            return x
        axes: list[int] = []
        for want, part in _split(hint, x):
            known = self.found.get(want, part) if _is_param(want) else part
            axes += [a for a in known if isinstance(a, int)]
        return x._renamed(Shape(axes))

    def into(self, f: FunctionType) -> FunctionType:
        """Copy of f whose body sees real axes in `x.sum(T)` or `net.Linear[C, F]()`.

        Type parameters are closure variables, so only those cells change.
        """
        return self._into(f, {param: self._value(param) for param in self.found})

    def _value(self, param: Param) -> Slot | Shape:
        found = self.found[param]
        if isinstance(param, TypeVar):
            return found[0]
        return Shape(a for a in found if isinstance(a, int))

    def _default(self, param: TypeVar) -> int:
        values = {p: self._value(p) for p in self.found}
        exact = {p: Exact(v) if isinstance(v, int) else v for p, v in values.items()}
        sizes = _show(tuple(v for v in values.values() if isinstance(v, Axis)))
        try:
            assert isinstance(param.evaluate_default, FunctionType)
            value = self._into(param.evaluate_default, exact)(Format.VALUE)
        except ShapeError as e:
            raise ShapeError(f"{param.__name__}: {e} ({sizes})") from None
        if not isinstance(value, int):
            raise ShapeError(f"{param.__name__}: {value}, expected int ({sizes})")
        return int(value)

    @staticmethod
    def _into(f: FunctionType, values: Mapping[Param, Slot | Shape]) -> FunctionType:
        cells = tuple(_replace(cell, values) for cell in f.__closure__ or ())
        g = FunctionType(
            f.__code__, f.__globals__, f.__name__, f.__defaults__, cells, f.__kwdefaults__
        )
        g.__annotate__ = f.__annotate__  # ty: ignore[invalid-assignment]
        g.__type_params__ = f.__type_params__
        return g


def _replace(cell: CellType, values: Mapping[Param, Slot | Shape]) -> CellType:
    try:
        content = cell.cell_contents
    except ValueError:  # empty cell: outer variable not set yet
        return cell
    return CellType(values[content]) if _is_param(content) and content in values else cell


def _same_length[D: DType, *S](hint: TensorHint, x: Tensor[D, *S]) -> bool:
    extra = 1 + len(x.shape) - len(hint.__args__)
    return extra == 0 or (extra >= -1 and any(_is_star(want) for want in hint.__args__))


def _split[D: DType, *S](hint: TensorHint, x: Tensor[D, *S]) -> Iterator[tuple[object, Slots]]:
    """(B, *S) and (2, 3, 4) -> (B, (2,)), (S, (3, 4))"""
    wants, given = hint.__args__, (x.dtype, *x.shape)
    extra = len(given) - len(wants)
    start = 0
    for want in wants:
        end = start + 1 + (extra if _is_star(want) else 0)
        yield want.__args__[0] if _is_star(want) else want, given[start:end]
        start = end


def _is_tensor(hint: object) -> TypeGuard[TensorHint]:
    return getattr(hint, "__origin__", None) is Tensor


def _is_star(want: object) -> TypeGuard[StarHint]:
    return getattr(want, "__origin__", None) is Unpack


def _is_param(want: object) -> TypeIs[Param]:
    return isinstance(want, (TypeVar, TypeVarTuple))


def _show(part: tuple[object, ...]) -> str:
    return ", ".join(p.__name__ if isinstance(p, type) else str(p) for p in part)


def _shape(hint: TensorHint, found: Mapping[Param, Slots]) -> str:
    """(B=2, D=784), or `B` if nothing is bound to it yet."""
    axes: list[object] = []
    for want in hint.__args__[1:]:
        if _is_star(want):
            star = want.__args__[0]
            axes += found.get(star, (f"*{star.__name__}",))
        elif isinstance(want, TypeVar):
            (size,) = found.get(want, (want.__name__,))
            is_unnamed = isinstance(size, int) and not isinstance(size, Axis)
            axes.append(Axis(want.__name__, size) if is_unnamed else size)
        else:
            axes.append(want)
    return f"({', '.join(map(str, axes))}{',' * (len(axes) == 1)})"
