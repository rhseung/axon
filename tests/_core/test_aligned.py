import pytest

from axon._core.aligned import aligned
from axon.tools.engine.symbols import Var

B, T, C = Var("B"), Var("T"), Var("C")


@pytest.mark.parametrize(
    ("b", "drawing"),
    [
        ([C], "  B, T, C\n* 1, 1, C\n---------\n  B, T, C"),
        ([], "  B, T, C\n* 1, 1, 1\n---------\n  B, T, C"),
        ("n", "  B, T, C\n*       n\n---------\n  B, T, C"),
    ],
)
def test_result(b: list[int] | str, drawing: str) -> None:
    assert aligned("*", [B, T, C], b, out=[B, T, C]) == drawing


def test_clash() -> None:
    assert aligned("*", [B, T, C], [B, C], axis=1) == "  B, T, C\n* 1, B, C\n     ^ T != B"
    assert aligned("+", [B, 784], [T, 784], axis=0) == "  B, 784\n+ T, 784\n  ^ B != T"
