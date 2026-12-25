"""axis_rules: `{"F": "4 * C"}`, the defaults of the type parameters in scope at a line."""

import ast

from axon.tools.engine.source import Source, type_params


def axis_rules(source: Source, line: int) -> dict[str, str]:
    found: dict[str, str] = {}
    nodes: list[ast.AST] = [source.tree] if source.tree else []
    while nodes:
        node = nodes.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt) and not _covers(child, line):
                continue
            nodes.append(child)
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                for name, p in type_params(child).items():
                    found.pop(name, None)  # an inner name hides the outer one
                    if p.default_value:
                        found[name] = ast.unparse(p.default_value)
    return found


def _covers(node: ast.stmt, line: int) -> bool:
    return node.lineno <= line <= (node.end_lineno or 0)
