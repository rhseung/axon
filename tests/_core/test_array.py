"""Array Protocol 이 두 라이브러리의 배열은 받고 다른 값은 막는지 ty 로 봐요.

`# ty: ignore` 가 붙은 줄은 ty 가 꼭 잡아야 하는 줄이에요. pyproject 의 unused-ignore-comment 가
오류라서, 잡지 못하게 되면 `ty check` 가 실패해요.
"""

from typing import TYPE_CHECKING

import numpy as np

from axon._core.backend import Array, Backend, backend_of

if TYPE_CHECKING:
    import mlx.core as mx


def compute(a: Array, b: Array) -> Array:
    """연산 본문처럼 배열에 연산자를 바로 써요."""
    return ((a + b) * a - b / 2.0) @ b**2 * (a > b)[0]


def test_operators(backend: Backend) -> None:
    a, b = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[0.0, 3.0], [1.0, 1.0]])
    y = compute(backend.from_numpy(a, "f32"), backend.from_numpy(b, "f32"))
    expected = ((a + b) * a - b / 2.0) @ b**2 * (a > b)[0]
    np.testing.assert_allclose(backend.to_numpy(backend.finish(y, "f32")), expected)


def accept(x: Array) -> None: ...


def check_accepted(
    anything: np.ndarray,
    f32: np.ndarray[tuple[int, int], np.dtype[np.float32]],
    f64: np.ndarray[tuple[int], np.dtype[np.float64]],
    i64: np.ndarray[tuple[int], np.dtype[np.int64]],
    bool_: np.ndarray[tuple[int], np.dtype[np.bool_]],
    m: mx.array,
) -> None:
    accept(anything)
    accept(f32)
    accept(f64)
    accept(i64)
    accept(bool_)
    accept(m)
    accept(f32 @ f32)
    accept(m > 0)


def check_rejected(a: Array) -> None:
    accept(3)  # ty: ignore[invalid-argument-type]
    accept(2.0)  # ty: ignore[invalid-argument-type]
    accept([1.0, 2.0])  # ty: ignore[invalid-argument-type]
    accept((1, 2))  # ty: ignore[invalid-argument-type]
    accept(np)  # ty: ignore[invalid-argument-type]
    backend_of([1.0])  # ty: ignore[invalid-argument-type]
    _ = a * "2"  # ty: ignore[unsupported-operator]
    a[0] = 1.0  # ty: ignore[invalid-assignment]
