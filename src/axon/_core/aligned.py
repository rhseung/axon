"""aligned: draw `x + y` after broadcasting, with 1 for each missing axis.

  B, T, C           B, T, C
* 1, 1, C         + 1, B, C
---------              ^ T != B
  B, T, C
"""

from collections.abc import Sequence


def aligned(
    op: str,
    a: Sequence[int] | str,
    b: Sequence[int] | str,
    *,
    out: Sequence[int] | None = None,
    axis: int = 0,
) -> str:
    """`a` or `b` is source text if it is a plain number. `axis` is where it failed, if no `out`."""
    ndim = max(len(s) for s in (a, b) if not isinstance(s, str))
    x, y = (s if isinstance(s, str) else [1] * (ndim - len(s)) + [*s] for s in (a, b))
    shapes = [s for s in (x, y, out) if s is not None and not isinstance(s, str)]
    widths = [max(len(str(size)) for size in column) for column in zip(*shapes, strict=True)]
    rows = [_row(s, widths) for s in (x, y, out) if s is not None]
    top, bottom, *result = (row.rjust(max(map(len, rows))) for row in rows)
    margin = " " * (len(op) + 1)
    drawing = f"{margin}{top}\n{op} {bottom}\n"
    if result:
        return f"{drawing}{'-' * len(margin + top)}\n{margin}{result[0]}"
    caret = len(top) - sum(w + 2 for w in widths[axis + 1 :])
    return f"{drawing}{margin}{'^':>{caret}} {x[axis]} != {y[axis]}"


def _row(x: Sequence[int] | str, widths: list[int]) -> str:
    if isinstance(x, str):
        return x
    cells = [str(size).rjust(w) for size, w in zip(x, widths, strict=True)]
    return ", ".join(cells) or "()"
