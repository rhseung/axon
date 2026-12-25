"""axis_math: where a file computes with axes."""

import ast

from axon.tools.engine.source import Source, Span, type_params


def axis_math(source: Source) -> list[Span]:
    """Spans of `4 * C`, `C // N`, `K**0.5`: only axes in scope and numbers.

    ty sees a TypeVar there and reports `unsupported-operator`. In hints it is a real error.
    """
    found: list[Span] = []
    if source.tree is not None:
        _visit(source.tree, frozenset(), found)
    return found


def _visit(node: ast.AST, axes: frozenset[str], found: list[Span]) -> None:
    hints: set[ast.expr | None] = set()
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            axes |= frozenset(type_params(node))
            hints = {node.returns}
        case ast.ClassDef():
            axes |= frozenset(type_params(node))
        case ast.arg() | ast.AnnAssign():
            hints = {node.annotation}
        case ast.BinOp() | ast.UnaryOp() | ast.Compare() if _is_math(node, axes):
            if any(isinstance(n, ast.Name) for n in ast.walk(node)):
                found.append(Span.of(node))
            return
    for child in ast.iter_child_nodes(node):
        if child not in hints:
            _visit(child, axes, found)


def _is_math(node: ast.expr, axes: frozenset[str]) -> bool:
    match node:
        case ast.Constant():
            return type(node.value) in (int, float)
        case ast.Name():
            return node.id in axes
        case ast.UnaryOp():
            return _is_math(node.operand, axes)
        case ast.BinOp():
            return _is_math(node.left, axes) and _is_math(node.right, axes)
        case ast.Compare():
            return all(_is_math(n, axes) for n in (node.left, *node.comparators))
    return False
