from axon.tools.engine import Source, axis_math


def found(text: str) -> list[str]:
    source = Source(text)
    return [source.lines[s.line - 1][s.col : s.end_col] for s in axis_math(source)]


def test_only_axes_and_numbers() -> None:
    assert found("class A[C, N, K = C // N, F = 2 * C // 3]: ...") == ["C // N", "2 * C // 3"]
    assert found("class A[C, F = 4 * D]: ...") == []
    assert found("def f[T](n):\n    T // 2, -T, T <= 8, T * n, 2 * 3") == ["T // 2", "-T", "T <= 8"]
    assert found("def f[T]: ...\nT // 2") == []


def test_hints_hold_names_only() -> None:
    assert found("def f[T](x: A[2 * T]) -> A[2 * T]:\n    y: A[2 * T] = T * 2") == ["T * 2"]
