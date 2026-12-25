import pytest

from axon._core.shape import Shape
from axon.tools.engine.aligned import aligned
from axon.tools.engine.symbols import Var

B, T, C = Var("B"), Var("T"), Var("C")


@pytest.mark.parametrize(
    ("b", "out", "drawing"),
    [
        (Shape([C]), Shape([B, T, C]), "  B, T, C\n* 1, 1, C\n---------\n  B, T, C"),
        (Shape(), Shape([B, T, C]), "  B, T, C\n* 1, 1, 1\n---------\n  B, T, C"),
        ("n", Shape([B, T, C]), "  B, T, C\n*       n\n---------\n  B, T, C"),
        (Shape([B, C]), None, "  B, T, C\n* 1, B, C\n     ^ T != B"),
        (Shape([C]), None, None),  # failed for another reason
    ],
)
def test_aligned(b: Shape | str, out: Shape | None, drawing: str | None) -> None:
    assert aligned("*", Shape([B, T, C]), b, out) == drawing


def test_wide_axes() -> None:
    a, b = Shape([B, 784]), Shape([T, 784])
    assert aligned("+", a, b, None) == "  B, 784\n+ T, 784\n  ^ B != T"
