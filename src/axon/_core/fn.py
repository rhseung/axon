"""Fn: base of models and layers.

TODO: parameter tree, train, update, backward
"""

from collections.abc import Mapping
from types import FunctionType, GenericAlias
from typing import ClassVar, Protocol, Self, TypeVar, TypeVarTuple, cast

from axon._core.binding import Binding, Param, Slot
from axon._core.dtype import DType
from axon._core.shape import ShapeError


class HasForward[F](Protocol):
    @property
    def forward(self) -> F: ...


class Fn:
    _axes: ClassVar[Binding] = Binding({})  # sizes of the class axes
    _sized: ClassVar[dict[tuple[type[Fn], str], type[Fn]]] = {}

    def __class_getitem__(
        cls, sizes: Slot | Param | tuple[Slot | Param, ...]
    ) -> type[Fn] | GenericAlias:
        """`MLP[784, 256]` -> subclass `MLP[D=784, H=256]`"""
        sizes = sizes if isinstance(sizes, tuple) else (sizes,)
        params = [p for p in cls.__type_params__ if isinstance(p, TypeVar)]
        if len(sizes) > len(params):
            raise ShapeError(f"{_title(cls)}: {len(sizes)} sizes, expected {len(params)}")
        slots: list[Slot] = []
        for size in sizes:
            if isinstance(size, (TypeVar, TypeVarTuple)):
                return GenericAlias(cls, sizes)  # class Wide[C](Linear[C, C])
            if not isinstance(size, int) and not (
                isinstance(size, type) and issubclass(size, DType)
            ):
                raise TypeError(f"{_title(cls)}: {size!r}, expected int or dtype")
            slots.append(size)

        if missing := [p.__name__ for p in params[len(sizes) :] if p.evaluate_default is None]:
            raise ShapeError(f"{_title(cls)}: missing {', '.join(missing)}")

        axes = Binding({p: (size,) for p, size in zip(params, slots, strict=False)})
        axes.fill(params)
        values = [axes.found[p][0] for p in params]
        title = ", ".join(v.__name__ if isinstance(v, type) else str(v) for v in values)
        key = (cls, f"{cls.__name__}[{title}]")  # "MLP[D=784, H=256]"
        if key not in Fn._sized:
            Fn._sized[key] = _bind_class(*key, axes)
        return Fn._sized[key]

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        if cls.__type_params__:
            raise ShapeError(f"{cls.__name__} has no sizes, use {_title(cls)}(...)")
        return super().__new__(cls)

    @property
    def __call__[F](self: HasForward[F]) -> F:
        """Typed as `forward`, so ty knows the shape of `model(x)`."""
        return cast(F, cast(Fn, self)._run)

    def _run(self, *args: object, **kwargs: object) -> object:
        cls = type(self)
        forward = cast("HasForward[FunctionType]", cls).forward
        hints = _hints(forward)
        names = forward.__code__.co_varnames[1 : forward.__code__.co_argcount]

        axes = Binding(cls._axes.found)
        for name, x in (*zip(names, args, strict=False), *kwargs.items()):
            axes.match(hints.get(name), x, f"{cls.__name__}: {name}")
        axes.fill(forward.__type_params__)

        named = [axes.attach(hints.get(n), x) for n, x in zip(names, args, strict=False)]
        kwargs = {name: axes.attach(hints.get(name), x) for name, x in kwargs.items()}
        out = axes.into(forward)(self, *named, *args[len(names) :], **kwargs)

        axes.match(hints.get("return"), out, f"{cls.__name__}: return")
        return axes.attach(hints.get("return"), out)


def _bind_class(cls: type[Fn], name: str, axes: Binding) -> type[Fn]:
    body: dict[str, object] = {
        key: axes.into(value)
        for key, value in vars(cls).items()
        if isinstance(value, FunctionType) and key != "__annotate_func__"
    }
    # class Wide[C](Linear[C, C]): Wide[8] also inherits from the sized Linear[C=8, C=8]
    parents = [
        base.__origin__[*(axes.found[a][0] if a in axes.found else a for a in base.__args__)]
        for base in vars(cls).get("__orig_bases__", ())
        if isinstance(base, GenericAlias) and issubclass(base.__origin__, Fn)
    ]
    found = axes.found
    for parent in parents:
        found = parent._axes.found | found
    body |= {"__module__": cls.__module__, "__doc__": cls.__doc__, "_axes": Binding(found)}
    return cast("type[Fn]", type(name, (cls, *parents), body))


def _title(cls: type[Fn]) -> str:
    """Heads[C, N, K]"""
    return f"{cls.__name__}[{', '.join(p.__name__ for p in cls.__type_params__)}]"


def _hints(forward: FunctionType) -> Mapping[str, object]:
    try:
        return forward.__annotations__  # cached by Python
    except TypeError as e:
        raise ShapeError(
            f"{forward.__qualname__}: no axis math in hints, use a default: [T, U = T // 2]"
        ) from e
