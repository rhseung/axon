"""Statements: follow names through a body."""

import ast
from collections.abc import Callable

from axon._core.tensor import Tensor
from axon.tools.engine.expressions import Expressions, item_of
from axon.tools.engine.names import Shared, positional
from axon.tools.engine.project import Module
from axon.tools.engine.report import Report
from axon.tools.engine.source import Span
from axon.tools.engine.symbols import AnyTensor, Star
from axon.tools.engine.values import Class, Env, Function, Object, Value, join_envs, show


class Statements(Expressions):
    def __init__(self, module: Module, env: Env, report: Report, shared: Shared) -> None:
        super().__init__(module, env, report, shared)
        self.is_module = False
        self.returns: ast.expr | None = None
        self.jumps: list[list[Env]] = []  # one list per loop: env at each break and continue

    def block(self, body: list[ast.stmt]) -> bool:
        """False if the end is never reached."""
        return all(self.statement(stmt) for stmt in body)

    def statement(self, stmt: ast.stmt) -> bool:
        match stmt:
            case ast.Assign():
                value = self.value(stmt.value)
                for target in stmt.targets:
                    self.assign(target, value)
            case ast.AnnAssign():
                hint = self.hint(stmt.annotation)
                value = self.value(stmt.value) if stmt.value else None
                if stmt.value:
                    self.check(stmt.value, value, hint, ast.unparse(stmt.target))
                self.assign(stmt.target, value if hint is None else hint, hinted=True)
            case ast.AugAssign():
                self.value(stmt.value)
                self.assign(stmt.target, None)
            case ast.Expr():
                self.value(stmt.value)
            case ast.Assert():
                self.value(stmt.test)
            case ast.Return():
                if stmt.value:
                    self.check(
                        stmt.value, self.value(stmt.value), self.hint(self.returns), "return"
                    )
                return False
            case ast.Raise():
                return False
            case ast.Break() | ast.Continue():
                self.jumps[-1].append(dict(self.env))
                return False
            case ast.If():
                self.value(stmt.test)
                return self.branches([stmt.body, stmt.orelse])
            case ast.For():
                self.loop(stmt, lambda: self.assign(stmt.target, item_of(self.value(stmt.iter))))
            case ast.While():
                self.loop(stmt, lambda: self.value(stmt.test))
            case ast.With():
                for item in stmt.items:
                    self.value(item.context_expr)
                    if item.optional_vars:
                        self.assign(item.optional_vars, None)
                return self.block(stmt.body)
            case ast.Try():
                handlers = [h.body for h in stmt.handlers]
                self.unsure(stmt, stmt.body, [*handlers, stmt.orelse, stmt.finalbody])
            case ast.Match():
                self.value(stmt.subject)
                self.unsure(stmt, [], [case.body for case in stmt.cases])
            case ast.Import() | ast.ImportFrom():
                for alias in stmt.names:
                    name = alias.asname or alias.name.split(".")[0]
                    self.env[name] = self.imported(self.module, stmt, name)
            case ast.FunctionDef():
                self.function(stmt)
                self.env[stmt.name] = Function(self.module, stmt, self.captured())
            case ast.ClassDef():
                self.klass(stmt)
                self.env[stmt.name] = Class(self.module, stmt, self.captured())
            case _:
                self.forget(stmt)
        return True

    def branches(self, bodies: list[list[ast.stmt]]) -> bool:
        before, after = self.env, []
        for body in bodies:
            self.env = dict(before)
            if self.block(body):
                after.append(self.env)
        self.env = join_envs(after)
        return bool(after)

    def loop(self, stmt: ast.For | ast.While, enter: Callable[[], object]) -> None:
        """Repeat the body until no name changes its shape. Report only the last turn."""
        before, report = self.env, self.report
        while True:
            self.report = Report()
            after = self.turn(stmt.body, enter, before)
            if _shown(after) == _shown(before):
                break
            before = after
        self.report = report
        self.env = self.turn(stmt.body, enter, before)
        self.block(stmt.orelse)

    def turn(self, body: list[ast.stmt], enter: Callable[[], object], before: Env) -> Env:
        self.env = dict(before)
        self.jumps.append([])
        enter()
        ends = [self.env] if self.block(body) else []
        return join_envs([before, *ends, *self.jumps.pop()])

    def unsure(self, stmt: ast.stmt, first: list[ast.stmt], rest: list[list[ast.stmt]]) -> None:
        """`rest` may start anywhere in `first`, so names assigned in `stmt` are unknown."""
        before = self.env
        self.env = dict(before)
        self.block(first)
        for body in (*rest, []):
            self.env = dict(before)
            self.forget(stmt)
            self.block(body)

    def forget(self, stmt: ast.stmt) -> None:
        for node in ast.walk(stmt):
            match node:
                case ast.Name(id=str(name), ctx=ast.Store() | ast.Del()):
                    self.env[name] = None
                case ast.MatchAs(name=str(name)) | ast.MatchStar(name=str(name)):
                    self.env[name] = None
                case ast.ExceptHandler(name=str(name)) | ast.AsyncFunctionDef(name=str(name)):
                    self.env[name] = None

    def function(self, node: ast.FunctionDef, me: Object | None = None) -> None:
        scope = type(self)(self.module, self.captured(), self.report, self.shared)
        scope.env |= scope.symbols(node)
        scope.returns = node.returns
        args = [*positional(node), *node.args.kwonlyargs]
        decorators = [d.id for d in node.decorator_list if isinstance(d, ast.Name)]
        if me and args and "staticmethod" not in decorators:
            scope.me = None if "classmethod" in decorators else me
            scope.env[args.pop(0).arg] = scope.me
        for arg in args:
            scope.env[arg.arg] = value = scope.hint(arg.annotation)
            end = arg.col_offset + len(arg.arg.encode())
            scope.know(Span(arg.lineno, arg.col_offset, arg.lineno, end), value)
        for arg in (node.args.vararg, node.args.kwarg):
            if arg:
                scope.env[arg.arg] = None
        scope.block(node.body)

    def klass(self, node: ast.ClassDef) -> None:
        scope = type(self)(self.module, self.captured(), self.report, self.shared)
        axes = scope.symbols(node)
        me = Object(Class(self.module, node, dict(scope.env), axes))
        scope.env |= axes
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef):
                scope.function(stmt, me)
            else:
                scope.statement(stmt)

    def captured(self) -> Env:
        """What an inner function sees. Tensors may change before it runs."""
        if self.is_module:
            return {}  # looked up in the whole file instead
        return {name: None if isinstance(v, Tensor) else v for name, v in self.env.items()}

    def check(self, node: ast.expr, value: Value, hint: Value, where: str) -> None:
        if isinstance(value, tuple) and isinstance(hint, tuple) and len(value) == len(hint):
            nodes = node.elts if isinstance(node, ast.Tuple) else [node] * len(value)
            for i, (n, v, h) in enumerate(zip(nodes, value, hint, strict=True)):
                self.check(n, v, h, f"{where}[{i}]")
        if isinstance(value, Tensor) and isinstance(hint, Tensor) and _differ(value, hint):
            self.problem(node, f"{where} {value.shape}, expected {hint.shape}")


def _differ(a: AnyTensor, b: AnyTensor) -> bool:
    """True only if they can't be the same shape."""
    x, y = a.shape, b.shape
    if any(isinstance(axis, Star) for axis in (*x, *y)):
        stars = [[i for i, axis in enumerate(s) if isinstance(axis, Star)] for s in (x, y)]
        if len(x) != len(y) or stars[0] != stars[1]:
            return False
    return len(x) != len(y) or any(p != q for p, q in zip(x, y, strict=True))


def _shown(env: Env) -> dict[str, str]:
    return {name: show(value) for name, value in env.items()}
