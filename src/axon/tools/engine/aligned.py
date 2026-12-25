"""aligned: draw `x + y` after broadcasting, with 1 for each missing axis.

  B, T, C           B, T, C
* 1, 1, C         + 1, B, C
---------              ^ T != B
  B, T, C
"""

from axon._core.shape import Shape, ShapeError, broadcast


def aligned(sign: str, a: Shape | str, b: Shape | str, out: Shape | None) -> str | None:
    """`a` or `b` is source text if it is a plain number. None if `out` is, for another reason."""
    ndim = max(len(s) for s in (a, b) if isinstance(s, Shape))
    a, b = (s if isinstance(s, str) else Shape([1] * (ndim - len(s)) + [*s]) for s in (a, b))
    shapes = [s for s in (a, b, out) if isinstance(s, Shape)]
    widths = [max(len(str(axis)) for axis in column) for column in zip(*shapes, strict=True)]
    rows = [_row(a, widths), _row(b, widths)]
    margin = " " * (len(sign) + 1)
    if out is not None:
        rows.append(_row(out, widths))
        top, bottom, last = (row.rjust(max(map(len, rows))) for row in rows)
        line = "-" * len(margin + top)
        return f"{margin}{top}\n{sign} {bottom}\n{line}\n{margin}{last}"
    if isinstance(a, str) or isinstance(b, str) or (found := _mismatch(a, b)) is None:
        return None
    i, x, y = found
    top, bottom = (row.rjust(max(map(len, rows))) for row in rows)
    caret = len(top) - sum(w + 2 for w in widths[i + 1 :])
    return f"{margin}{top}\n{sign} {bottom}\n{margin}{'^':>{caret}} {x} != {y}"


def _row(x: Shape | str, widths: list[int]) -> str:
    if isinstance(x, str):
        return x
    cells = [str(axis).rjust(w) for axis, w in zip(x, widths, strict=True)]
    return ", ".join(cells) or "()"


def _mismatch(a: Shape, b: Shape) -> tuple[int, int, int] | None:
    """Position and the two axes, the last such pair like `broadcast`."""
    for i, (x, y) in reversed([*enumerate(zip(a, b, strict=True))]):
        try:
            broadcast(Shape([x]), Shape([y]))
        except ShapeError:
            return i, x, y
    return None
