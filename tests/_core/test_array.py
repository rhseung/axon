"""Checked by ty: an unused `ty: ignore` is an error."""

from typing import TYPE_CHECKING

import numpy as np

from axon._core.backend import Array, backend_of

if TYPE_CHECKING:
    import mlx.core as mx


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
    _ = a + a  # ty: ignore[unsupported-operator]
    a[0] = 1.0  # ty: ignore[invalid-assignment]
