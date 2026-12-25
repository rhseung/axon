"""Source: text of one file and its AST."""

import ast
import re
from functools import cached_property
from typing import NamedTuple

LINE_END = re.compile(r"\r\n|\r|\n")


class Span(NamedTuple):
    """Lines from 1, columns from 0 in UTF-8 bytes, like `ast`."""

    line: int
    col: int
    end_line: int
    end_col: int

    @classmethod
    def of(cls, node: ast.expr) -> Span:
        end_line, end_col = node.end_lineno, node.end_col_offset
        assert end_line is not None and end_col is not None
        return cls(node.lineno, node.col_offset, end_line, end_col)

    def covers(self, line: int, col: int) -> bool:
        return (self.line, self.col) <= (line, col) < (self.end_line, self.end_col)


class Source:
    def __init__(self, text: str) -> None:
        self.text = text

    @cached_property
    def lines(self) -> list[str]:
        return LINE_END.split(self.text)

    @cached_property
    def tree(self) -> ast.Module | None:
        """Half-typed lines are read as `pass`, so the rest of the file keeps its shapes."""
        lines = list(self.lines)
        for _ in range(5):
            try:
                return ast.parse("\n".join(lines))
            except SyntaxError as e:
                at = (e.lineno or 0) - 1
                if not 0 <= at < len(lines) or lines[at].strip() == "pass":
                    return None
                indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
                lines[at] = f"{indent}pass"
            except ValueError:  # null bytes
                return None
        return None

    def sign_span(self, left: ast.expr, right: ast.expr, sign: str) -> Span | None:
        """`+` between two operands. Parentheses, comments and line ends may be there too."""
        _, _, line, col = Span.of(left)
        end = Span.of(right)[:2]
        while (line, col) < end:
            head, _, _ = self.lines[line - 1].encode()[col:].partition(b"#")
            if (at := head.find(sign.encode())) >= 0:
                return Span(line, col + at, line, col + at + len(sign))
            line, col = line + 1, 0
        return None

    def column(self, line: int, col: int, encoding: str) -> int:
        """UTF-8 byte column -> column in `encoding`."""
        head = self.lines[line - 1].encode()[:col].decode(errors="ignore")
        return _length(head, encoding)

    def byte_column(self, line: int, col: int, encoding: str) -> int:
        """Column in `encoding` -> UTF-8 byte column."""
        text = self.lines[line - 1] if line <= len(self.lines) else ""
        return len(text[: _index(text, col, encoding)].encode())

    def offset(self, line: int, col: int, encoding: str) -> int:
        """Line from 1 and column in `encoding` -> index into the whole text."""
        starts = [0, *(m.end() for m in LINE_END.finditer(self.text))]
        if line > len(starts):
            return len(self.text)
        return starts[line - 1] + _index(self.lines[line - 1], col, encoding)


def type_params(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> dict[str, ast.TypeVar | ast.TypeVarTuple]:
    return {p.name: p for p in node.type_params if isinstance(p, (ast.TypeVar, ast.TypeVarTuple))}


def _index(text: str, col: int, encoding: str) -> int:
    if text.isascii() or encoding == "utf-32":
        return min(col, len(text))
    at = 0
    for i, char in enumerate(text):
        if at >= col:
            return i
        at += _length(char, encoding)
    return len(text)


def _length(text: str, encoding: str) -> int:
    match encoding:
        case "utf-8":
            return len(text.encode())
        case "utf-16":
            return len(text.encode("utf-16-le")) // 2
        case _:  # utf-32: one per character
            return len(text)
