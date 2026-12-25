"""What an expression can be during inference. None means unknown."""

import ast
from dataclasses import dataclass

from axon._core.dtype import DType
from axon._core.tensor import Tensor
from axon.tools.engine.project import Module
from axon.tools.engine.symbols import AnyTensor

type Value = (
    AnyTensor
    | float  # also int, Axis, Var
    | type[DType | AnyTensor]
    | Class
    | Object
    | Function
    | Module
    | Many
    | tuple[Value, ...]
    | None
)
type Env = dict[str, Value]


@dataclass(frozen=True, slots=True, eq=False)
class Class:
    """`Linear`, or `Linear[C, F]` with `axes = {"I": C, "O": F}`."""

    module: Module
    node: ast.ClassDef
    outer: Env  # names around a class in a function
    axes: Env | None = None

    @property
    def names(self) -> Env:
        """What the class body sees."""
        return self.outer | (self.axes or {})

    def __str__(self) -> str:
        if not self.axes:
            return self.node.name
        return f"{self.node.name}[{', '.join(map(show, self.axes.values()))}]"


@dataclass(frozen=True, slots=True, eq=False)
class Object:
    """An instance: `Linear[C, F]()`."""

    cls: Class


@dataclass(frozen=True, slots=True, eq=False)
class Function:
    module: Module
    node: ast.FunctionDef
    outer: Env
    me: Object | None = None  # self of a method


@dataclass(frozen=True, slots=True, eq=False)
class Many:
    """A list or generator whose items are all alike: `[Block[C]() for _ in range(n)]`."""

    item: Value


def show(value: Value) -> str:
    match value:
        case Tensor():
            return value._title()
        case Object():
            return f"{value.cls}()"
        case Function():
            return f"{value.node.name} at {value.module.path}:{value.node.lineno}"
        case Many():
            return f"[{show(value.item)}, ...]"
        case tuple():
            return f"({', '.join(map(show, value))})"
        case type():
            return value.__name__
        case Module():
            return str(value.path)
        case None:
            return "?"
    return str(value)


def join(a: Value, b: Value) -> Value:
    """The value after two branches: known only if both agree."""
    return a if show(a) == show(b) else None


def join_envs(envs: list[Env]) -> Env:
    out: Env = {}
    for env in envs:
        for name, value in env.items():
            out[name] = join(out[name], value) if name in out else value
    return out
