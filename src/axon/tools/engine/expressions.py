"""Expressions: the value of each expression."""

import ast
import operator
from collections.abc import Callable
from typing import TypeVar, cast

from axon._core.aligned import aligned
from axon._core.binding import Binding
from axon._core.dtype import DType, f64
from axon._core.dtype import bool as bool_
from axon._core.shape import Shape, ShapeError, broadcast
from axon._core.tensor import Tensor
from axon.tools.engine.names import Names, Params, is_dtype, positional
from axon.tools.engine.report import Operation
from axon.tools.engine.source import Span, type_params
from axon.tools.engine.symbols import AnyTensor, Count, Star, Var, has_star, is_dtype_var, stand_in
from axon.tools.engine.values import Class, Env, Function, Many, Object, Value, join

BINARY: dict[type[ast.operator], Callable[..., object]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.MatMult: operator.matmul,
}
COMPARE: dict[type[ast.cmpop], Callable[..., object]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
SIGNS: dict[type[ast.operator | ast.cmpop], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
    ast.MatMult: "@",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}
NEW_SIZES = {"concat", "split"}  # sizes of 1 add up to a wrong size


class Expressions(Names):
    def assign(self, target: ast.expr, value: Value, *, hinted: bool = False) -> None:
        match target:
            case ast.Name():
                self.env[target.id] = value
                self.know(Span.of(target), value)
            case ast.Attribute():
                if self.me and self.value(target.value) is self.me:
                    if target.attr in self.attrs and not hinted:
                        self.attrs[target.attr] = join(self.attrs[target.attr], value)
                    else:
                        self.attrs[target.attr] = value
                    self.know(attr_span(target), value)
            case ast.Tuple() | ast.List():
                items: tuple[Value, ...] = (None,) * len(target.elts)
                is_plain = not any(isinstance(t, ast.Starred) for t in target.elts)
                if is_plain and isinstance(value, Many):
                    items = (value.item,) * len(items)
                elif is_plain and isinstance(value, tuple) and len(value) == len(items):
                    items = value
                for t, item in zip(target.elts, items, strict=True):
                    self.assign(t, item)
            case ast.Starred():
                self.assign(target.value, None)
            case _:
                self.value(target)

    def value(self, node: ast.expr) -> Value:
        match node:
            case ast.Constant():
                return node.value if isinstance(node.value, (int, float)) else None
            case ast.Name():
                value = self.name(node.id)
                self.know(Span.of(node), value)
                return value
            case ast.Attribute():
                value = self.attribute(self.value(node.value), node.attr)
                self.know(attr_span(node), value)
                return value
            case ast.Tuple() | ast.List():
                items = tuple(self.value(e) for e in node.elts)
                return None if any(isinstance(e, ast.Starred) for e in node.elts) else items
            case ast.ListComp() | ast.GeneratorExp():
                return self.comprehension(node)
            case ast.Subscript():
                return self.subscript(node)
            case ast.BinOp():
                a, b = self.value(node.left), self.value(node.right)
                if isinstance(a, Tensor) or isinstance(b, Tensor):
                    f = BINARY.get(type(node.op))
                    out = self.apply(node, f, a, b) if f else None
                    self.draw(node, node.op, (node.left, a), (node.right, b), out)
                    return out
                return _math(node.op, a, b)
            case ast.Compare(ops=[op], comparators=[right]):
                a, b = self.value(node.left), self.value(right)
                f = COMPARE.get(type(op))
                is_tensor = isinstance(a, Tensor) or isinstance(b, Tensor)
                out = self.apply(node, f, a, b) if f and is_tensor else None
                self.draw(node, op, (node.left, a), (right, b), out)
                return out
            case ast.UnaryOp(op=ast.USub()):
                x = self.value(node.operand)
                if isinstance(x, Tensor):
                    return self.apply(node, operator.neg, x)
                is_number = isinstance(x, (int, float)) and not isinstance(x, (Var, Count))
                return -x if is_number else _math(ast.Sub(), 0, x)
            case ast.IfExp():
                self.value(node.test)
                return join(self.value(node.body), self.value(node.orelse))
            case ast.NamedExpr():
                value = self.value(node.value)
                self.assign(node.target, value)
                return value
            case ast.Call():
                return self.call(node)
            case ast.Lambda() | ast.SetComp() | ast.DictComp():
                return None
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.value(child)
        return None

    def comprehension(self, node: ast.ListComp | ast.GeneratorExp) -> Value:
        before = self.env
        self.env = dict(before)

        for generator in node.generators:
            self.assign(generator.target, item_of(self.value(generator.iter)))
            for test in generator.ifs:
                self.value(test)

        item = self.value(node.elt)
        self.env = before
        return Many(item)

    def subscript(self, node: ast.Subscript) -> Value:
        base, key = self.value(node.value), self.value(node.slice)

        match base:
            case Class():
                given = key if isinstance(key, tuple) else (key,)
                return self.bind(base, given)
            case Many():
                return base.item if isinstance(key, int) else None
            case tuple():
                is_index = type(key) is int and -len(base) <= key < len(base)
                return base[key] if is_index else None
        return None

    def call(self, node: ast.Call) -> Value:
        args = [self.value(a) for a in node.args]
        kwargs = {k.arg or "**": self.value(k.value) for k in node.keywords}
        is_plain = "**" not in kwargs and not any(isinstance(a, ast.Starred) for a in node.args)

        if isinstance(node.func, ast.Attribute):
            base = self.value(node.func.value)
            if isinstance(base, Tensor):
                out = self.method(node, base, node.func.attr, args, kwargs) if is_plain else None
                self.flow(node, [base, *args, *kwargs.values()], out)
                return out
            f = self.attribute(base, node.func.attr)
        else:
            f = self.value(node.func)

        if isinstance(f, Class):
            return Object(self.bind(f, ()) if f.axes is None else f)
        if isinstance(f, Object):
            f = self.attribute(f, "forward")

        out = self.invoke(node, f, args, kwargs) if is_plain and isinstance(f, Function) else None
        self.flow(node, [*args, *kwargs.values()], out)
        return out

    def method(
        self, node: ast.expr, x: AnyTensor, name: str, args: list[Value], kwargs: Env
    ) -> Value:
        # may be DT, which runs as f64
        if name == "astype" and len(args) == 1 and is_dtype(args[0]):
            return stand_in(cast("type[DType]", args[0]), x.shape)

        numbers = [type(a) for a in (*args, *kwargs.values()) if type(a) in (int, Count)]
        if name.startswith("_") or name in NEW_SIZES or Count in numbers:
            return None

        if name == "reshape":
            sizes = [a for a in args if isinstance(a, int)]
            is_known = len(sizes) == len(args) and all(a > 0 for a in sizes)
            return stand_in(x.dtype, Shape(sizes)) if is_known else None

        if numbers and name != "where" and has_star(x):  # x.sum(-1): which axis?
            return None

        def run(x: object, *xs: object) -> object:
            options = zip(kwargs, xs[len(args) :], strict=True)
            return getattr(x, name)(*xs[: len(args)], **dict(options))

        return self.apply(node, run, x, *args, *kwargs.values())

    def apply(self, node: ast.expr, f: Callable[..., object], *xs: Value) -> Value:
        """Run the real op on stand-ins."""
        if any(x is None for x in xs):
            return None

        tensors = [x for x in xs if isinstance(x, Tensor)]
        generic = next((x.dtype for x in tensors if is_dtype_var(x.dtype)), None)
        if generic:  # DT runs as f64
            if any(x.dtype not in (generic, bool_) for x in tensors):
                return None
            xs = tuple(
                stand_in(f64, x.shape) if isinstance(x, Tensor) and x.dtype is generic else x
                for x in xs
            )

        try:
            out = f(*xs)
        except ShapeError as e:
            if not any(map(has_star, tensors)):
                self.problem(node, str(e))
            return None
        except Exception:  # no such op yet, or wrong dtypes, which ty reports
            return None

        if not isinstance(out, Tensor):
            return None

        return stand_in(generic if generic and out.dtype is f64 else out.dtype, out.shape)

    def invoke(self, node: ast.AST, f: Function, args: list[Value], kwargs: Env) -> Value:
        """What `f` returns by its hints. Axes are bound by the same Binding as at runtime."""
        scope = self.silent(f.module, f.outer)
        params = scope.params(f.node)
        names = positional(f.node)[1 if f.me else 0 :]
        hints = {a.arg: a.annotation for a in (*names, *f.node.args.kwonlyargs)}
        given = {a.arg: x for a, x in zip(names, args, strict=False)} | kwargs
        title = str(f.me.cls) if f.me else f.node.name
        axes = Binding({})

        for name, x in given.items():
            hint = scope.tensor_hint(hints.get(name), params)
            if hint is None or not isinstance(x, Tensor):
                continue

            try:
                axes.match(hint, x, f"{title}: {name}")
            except ShapeError as e:
                if not has_star(x):
                    self.problem(node, str(e))
                return None
            except TypeError:  # ty reports dtypes
                return None

        scope.env |= _found(params, axes)
        for name, p in type_params(f.node).items():
            if scope.env[name] is None and isinstance(p, ast.TypeVar) and p.default_value:
                default = scope.value(p.default_value)
                scope.env[name] = default if is_dtype(default) else Var(name)

        return scope.hint(f.node.returns)

    # Drawings for hover

    def draw(
        self,
        node: ast.expr,
        op: ast.operator | ast.cmpop,
        left: tuple[ast.expr, Value],
        right: tuple[ast.expr, Value],
        out: Value,
    ) -> None:
        sign = SIGNS.get(type(op))
        shapes = [x.shape for _, x in (left, right) if isinstance(x, Tensor)]

        if not sign or not shapes:
            return
        if out is None and any(isinstance(axis, Star) for shape in shapes for axis in shape):
            return

        if isinstance(op, ast.MatMult):
            drawing = _flow(shapes, out)
        else:
            a, b = (x.shape if isinstance(x, Tensor) else ast.unparse(n) for n, x in (left, right))
            if out is None and (left[1] is None or right[1] is None):
                return
            if isinstance(out, Tensor):
                drawing = aligned(sign, a, b, out=out.shape)
            else:
                drawing = _clash(sign, a, b)

        span = self.module.source.sign_span(left[0], right[0], sign)
        if drawing and span:
            self.report.operations.append(Operation(span, Span.of(node), drawing, out is None))

    def flow(self, node: ast.Call, inputs: list[Value], out: Value) -> None:
        span = _name_span(node.func)
        drawing = _flow([x.shape for x in inputs if isinstance(x, Tensor)], out)
        if span and drawing:
            self.report.operations.append(Operation(span, Span.of(node), drawing))


def _clash(sign: str, a: Shape | str, b: Shape | str) -> str | None:
    """The drawing in the error of `a + b`. None if it failed for another reason."""
    if isinstance(a, str) or isinstance(b, str):
        return None
    try:
        broadcast(a, b, sign)
    except ShapeError as e:
        return e.__notes__[0]
    return None


def attr_span(node: ast.Attribute) -> Span:
    """`fc1` in `self.fc1`"""
    *_, line, end = Span.of(node)
    return Span(line, end - len(node.attr.encode()), line, end)


def _name_span(f: ast.expr) -> Span | None:
    """`Linear` in `net.Linear[C, F]()(x)`"""
    match f:
        case ast.Name():
            return Span.of(f)
        case ast.Attribute():
            return attr_span(f)
        case ast.Call():
            return _name_span(f.func)
        case ast.Subscript():
            return _name_span(f.value)
    return None


def _flow(inputs: list[Shape], out: Value) -> str | None:
    outs = [x.shape for x in (out if isinstance(out, tuple) else (out,)) if isinstance(x, Tensor)]
    if not inputs or not outs or (isinstance(out, tuple) and len(outs) < len(out)):
        return None
    return " -> ".join(", ".join(map(str, shapes)) for shapes in (inputs, outs))


def item_of(value: Value) -> Value:
    """`x` in `for x in value`"""
    if isinstance(value, Many):
        return value.item
    if not isinstance(value, tuple) or not value:
        return None

    item = value[0]
    for other in value[1:]:
        item = join(item, other)

    return item


def _math(op: ast.operator, a: Value, b: Value) -> Value:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    if isinstance(a, float) or isinstance(b, float) or isinstance(op, ast.Div):
        return 1.0  # only its type matters
    return Count(1)


def _found(params: Params, axes: Binding) -> Env:
    out: Env = {}
    for name, param in params.items():
        found = axes.found.get(param)
        if found is None or (isinstance(param, TypeVar) and isinstance(found[0], Star)):
            out[name] = None
        elif not isinstance(param, TypeVar):
            out[name] = found
        elif type(found[0]) is int:
            out[name] = Var(name, found[0])
        else:
            out[name] = found[0]

    return out
