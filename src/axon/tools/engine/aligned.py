"""aligned: draw `x + y` the way broadcasting reads it, from the right.

  B, T, C           B, T, C
*       C         +    B, C
---------              ^ T != B
  B, T, C
"""

from itertools import zip_longest

from axon._core.shape import Shape, ShapeError, broadcast


def aligned(sign: str, a: Shape | str, b: Shape | str, out: Shape | None) -> str | None:
    """`a` or `b` is source text if it is a plain number. None if `out` is, for another reason."""
    shapes = [s for s in (a, b, out) if isinstance(s, Shape)]
    columns = [*zip_longest(*map(reversed, shapes), fillvalue="")]  # from the right
    widths = [max(len(str(axis)) for axis in column) for column in columns]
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
    caret = len(top) - sum(w + 2 for w in widths[:i])
    return f"{margin}{top}\n{sign} {bottom}\n{margin}{'^':>{caret}} {x} != {y}"


def _row(x: Shape | str, widths: list[int]) -> str:
    if isinstance(x, str):
        return x
    cells = [str(axis).rjust(w) for axis, w in zip(reversed(x), widths, strict=False)]
    return ", ".join(reversed(cells)) or "()"


def _mismatch(a: Shape, b: Shape) -> tuple[int, int, int] | None:
    """Position from the right, and the two axes."""
    for i, (x, y) in enumerate(zip(reversed(a), reversed(b), strict=False)):
        try:
            broadcast(Shape([x]), Shape([y]))
        except ShapeError:
            return i, x, y
    return None
