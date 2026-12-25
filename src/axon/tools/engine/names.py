"""Names: what names, attributes and hints mean in one scope."""

import ast
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from types import GenericAlias
from typing import Self, TypeVar, TypeVarTuple, Unpack

from axon._core.dtype import DTYPES, DType, floating, integer, number
from axon._core.shape import Shape
from axon._core.tensor import Tensor
from axon.tools.engine.project import AXON, Module, Project
from axon.tools.engine.report import Known, Problem, Report
from axon.tools.engine.source import Span, type_params
from axon.tools.engine.symbols import Count, Star, Var, dtype_var, stand_in
from axon.tools.engine.values import Class, Env, Function, Object, Value

type Params = Mapping[str, TypeVar | TypeVarTuple]

TENSOR = AXON / "_core/tensor.py"
DTYPE = AXON / "_core/dtype.py"


class Shared:
    """Kept for one `infer` call."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.imports: dict[tuple[ast.stmt, str], Value] = {}
        self.attrs: dict[tuple[ast.ClassDef, str], Env] = {}  # self.fc1, ... of MLP[C]
        self.active: set[tuple[ast.stmt, str]] = set()  # top-level names being looked up


class Names(ABC):
    def __init__(self, module: Module, env: Env, report: Report, shared: Shared) -> None:
        self.module, self.env, self.report, self.shared = module, env, report, shared
        self.me: Object | None = None
        self.attrs: Env = {}  # assigned to self in this scope

    @abstractmethod
    def value(self, node: ast.expr) -> Value: ...

    @abstractmethod
    def block(self, body: list[ast.stmt]) -> bool: ...

    @abstractmethod
    def invoke(self, node: ast.AST, f: Function, args: list[Value], kwargs: Env) -> Value: ...

    def silent(self, module: Module, env: Env) -> Self:
        return type(self)(module, dict(env), Report(), self.shared)

    # Report

    def problem(self, node: ast.AST, message: str) -> None:
        if isinstance(node, ast.expr):
            self.report.problems.append(Problem(Span.of(node), message))

    def know(self, span: Span, value: Value) -> None:
        if isinstance(value, Tensor):
            names = (
                "Tensor",
                value.dtype.__name__,
                *(a.name for a in value.shape if isinstance(a, Var)),
            )
            sizes = any(isinstance(a, Var) and a.size is not None for a in value.shape)
            is_hint = not sizes and all(self.name(name) is not None for name in names)
            self.report.known.append(Known(span, value._title(), is_hint))

    # Names

    def name(self, name: str) -> Value:
        return self.env[name] if name in self.env else self.top_level(self.module, name)

    def top_level(self, module: Module, name: str) -> Value:
        """A name defined at the top of a file."""
        if module.path == TENSOR and name == "Tensor":
            return Tensor
        if module.path == DTYPE:
            for dtype in (DType, number, integer, floating, *DTYPES):
                if dtype.__name__ == name:
                    return dtype

        stmts = module.defs.get(name, [])
        if len(stmts) != 1 or (stmts[0], name) in self.shared.active:
            return None

        self.shared.active.add((stmts[0], name))
        try:
            match stmts[0]:
                case ast.ClassDef() as node:
                    return Class(module, node, {})
                case ast.FunctionDef() as node:
                    return Function(module, node, {})
                case ast.Import() | ast.ImportFrom() as stmt:
                    return self.imported(module, stmt, name)
                case ast.Assign() | ast.AnnAssign() as stmt:
                    scope = self.silent(module, {})
                    scope.block([stmt])
                    return scope.env.get(name)
        finally:
            self.shared.active.discard((stmts[0], name))

        return None

    def imported(self, module: Module, stmt: ast.Import | ast.ImportFrom, name: str) -> Value:
        known = self.shared.imports
        if (stmt, name) not in known:
            try:
                found = module.imported(self.shared.project, stmt, name)
            except LookupError, OSError, UnicodeDecodeError:
                found = None
            known[stmt, name] = self.top_level(*found) if isinstance(found, tuple) else found

        return known[stmt, name]

    def attribute(self, base: Value, name: str) -> Value:
        if isinstance(base, Module):
            if name in base.defs:
                return self.top_level(base, name)
            try:
                return base.submodule(self.shared.project, name)
            except LookupError, OSError, UnicodeDecodeError:
                return None
        if not isinstance(base, Object):
            return None

        if base is self.me and name in self.attrs:
            return self.attrs[name]

        for cls in self.mro(base.cls):
            for node in cls.node.body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    return self.member(cls, node, base)
            attrs = self.attrs_of(cls)
            if name in attrs:
                return attrs[name]

        return None

    def member(self, cls: Class, node: ast.FunctionDef, me: Object) -> Value:
        f = Function(cls.module, node, cls.names, me)
        match [d.id for d in node.decorator_list if isinstance(d, ast.Name)]:
            case []:
                return f if not node.decorator_list else None
            case ["staticmethod"]:
                return Function(cls.module, node, cls.names)
            case ["property"]:
                return self.invoke(node, f, [], {})
        return None

    # Classes

    def mro(self, cls: Class) -> Iterator[Class]:
        """Left to right, depth first."""
        yield cls
        scope = self.silent(cls.module, cls.names)
        for base in cls.node.bases:
            parent = scope.value(base)
            if isinstance(parent, Class) and parent.node is not cls.node:
                yield from self.mro(self.bind(parent, ()) if parent.axes is None else parent)

    def attrs_of(self, cls: Class) -> Env:
        """What the class body and `__init__` put on self."""
        key = cls.node, str(cls)
        if key not in self.shared.attrs:
            self.shared.attrs[key] = {}  # __init__ may read self
            scope = self.silent(cls.module, cls.names)
            for stmt in cls.node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    scope.attrs[stmt.target.id] = scope.hint(stmt.annotation)
            for stmt in cls.node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                    args = [*positional(stmt), *stmt.args.kwonlyargs]
                    scope.env |= {a.arg: scope.hint(a.annotation) for a in args}
                    scope.me = scope.env[args[0].arg] = Object(cls)
                    scope.block(stmt.body)
            self.shared.attrs[key] = scope.attrs
        return self.shared.attrs[key]

    def bind(self, cls: Class, given: tuple[Value, ...]) -> Class:
        """`Linear[C, 4 * C]`: the second axis is computed, so it gets the name in `Linear`."""
        axes: Env = {}
        scope = self.silent(cls.module, cls.outer)
        params = type_params(cls.node)

        for i, (name, p) in enumerate(params.items()):
            if isinstance(p, ast.TypeVarTuple):
                end = len(given) - (len(params) - i - 1)
                axes[name] = given[i:end] if given and all(v is not None for v in given) else None
                given = (*given[:i], None, *given[end:])
            elif i < len(given):
                axes[name] = _named(name, given[i])
            elif p.default_value:
                default = scope.value(p.default_value)
                axes[name] = default if is_dtype(default) else Var(name)
            else:
                axes[name] = None

        return Class(cls.module, cls.node, cls.outer, axes)

    # Type parameters and hints

    def params(self, node: ast.FunctionDef | ast.ClassDef) -> Params:
        found: dict[str, TypeVar | TypeVarTuple] = {}
        for name, p in type_params(node).items():
            if isinstance(p, ast.TypeVarTuple):
                found[name] = TypeVarTuple(name)  # ty: ignore[invalid-legacy-type-variable]
            else:
                values = [self.value(e) for e in (p.bound, p.default_value) if e]
                bound = DType if any(map(is_dtype, values)) else None
                found[name] = TypeVar(name, bound=bound)  # ty: ignore[invalid-legacy-type-variable]

        return found

    def symbols(self, node: ast.FunctionDef | ast.ClassDef) -> Env:
        """What `B`, `*S`, `DT` are inside the body."""
        out: Env = {}
        for name, p in self.params(node).items():
            if isinstance(p, TypeVarTuple):
                out[name] = (Star(name),)
            else:
                out[name] = dtype_var(name) if p.__bound__ else Var(name)

        return out

    def hint(self, node: ast.expr | None) -> Value:
        """What a value with this annotation is."""
        match node:
            case ast.Subscript(value=ast.Name(id="tuple"), slice=ast.Tuple(elts=elts)):
                return tuple(self.hint(e) for e in elts)
            case ast.Subscript() if self.quiet(node.value) is Tensor:
                parts = self.parts(node, {})
                if parts is None:
                    return None
                dtype, *axes = parts
                assert isinstance(dtype, type) and issubclass(dtype, DType)
                return stand_in(dtype, Shape(a for a in axes if isinstance(a, int)))
            case ast.Name() | ast.Attribute() | ast.Subscript():
                found = self.quiet(node)
                if isinstance(found, Class):
                    return Object(self.bind(found, ()) if found.axes is None else found)
        return None

    def tensor_hint(self, node: ast.expr | None, params: Params) -> GenericAlias | None:
        """`Tensor[f32, *S, I]` the way Binding reads it."""
        if not isinstance(node, ast.Subscript) or self.quiet(node.value) is not Tensor:
            return None
        parts = self.parts(node, params)
        return None if parts is None else GenericAlias(Tensor, parts)

    def parts(self, node: ast.Subscript, params: Params) -> tuple[object, ...] | None:
        elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        found: list[object] = []
        for i, elt in enumerate(elts):
            inner = elt.value if isinstance(elt, ast.Starred) else elt
            param = params.get(inner.id) if isinstance(inner, ast.Name) else None
            if isinstance(param, TypeVarTuple):
                found.append(Unpack[param])
            elif param:
                found.append(param)
            else:
                value = self.quiet(inner)
                for v in value if isinstance(value, tuple) else (value,):
                    if not (is_dtype(v) if i == 0 else isinstance(v, int) and type(v) is not Count):
                        return None
                    found.append(v)

        return tuple(found)

    def quiet(self, node: ast.expr) -> Value:
        report, self.report = self.report, Report()
        try:
            return self.value(node)
        finally:
            self.report = report


def positional(node: ast.FunctionDef) -> list[ast.arg]:
    return [*node.args.posonlyargs, *node.args.args]


def is_dtype(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, DType)


def _named(name: str, value: Value) -> Value:
    if isinstance(value, Count):
        return Var(name)
    return Var(name, value) if type(value) is int else value
