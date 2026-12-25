"""백엔드가 달라도 dtype, 값, 복사, 난수 규칙이 같은지 봐요."""

import io
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from axon._core.backend import Array, Backend, Namespace, backend_of, load
from axon._core.dtype import DType, bf16, bool_, f16, f32, f64, i32, i64

DTYPES: list[type[DType]] = [bool_, i32, i64, f16, bf16, f32, f64]
FLOATS: list[type[DType]] = [f16, bf16, f32, f64]


def skip_if_unsupported(backend: Backend, dtype: type[DType]) -> None:
    if backend.name == "mlx" and dtype == f64:
        import mlx.core as mx

        if mx.default_device().type == mx.gpu:
            pytest.skip("Metal 은 f64 를 계산하지 못해요")


@pytest.mark.parametrize("dtype", DTYPES)
def test_numpy_round_trip(backend: Backend, dtype: type[DType]) -> None:
    skip_if_unsupported(backend, dtype)
    a = np.array([[0.0, 1.0, 2.5], [3.0, 4.0, 5.0]])
    x = backend.from_numpy(a, dtype)
    assert backend.dtype_of(x) == dtype
    back = backend.to_numpy(x)
    expected = a.astype(load("numpy").dtype(dtype))
    assert back.dtype == expected.dtype
    np.testing.assert_array_equal(back, expected)


@pytest.mark.parametrize("dtype", [f32, bf16])
def test_numpy_exchange_copies(backend: Backend, dtype: type[DType]) -> None:
    source = np.ones(3, dtype=load("numpy").dtype(dtype))
    x = backend.from_numpy(source, dtype)
    source[0] = 9
    backend.to_numpy(x)[1] = 9
    np.testing.assert_array_equal(backend.to_numpy(x), [1, 1, 1])


def test_backend_of(backend: Backend) -> None:
    assert backend_of(backend.from_numpy(np.ones(2), f32)) is backend


def test_cast_makes_zero_dim_array(backend: Backend) -> None:
    x = backend.from_numpy(np.array(1.5), f32)
    y = backend.cast(backend.xp.add(x, x), i64)  # np.add gives a scalar here
    assert type(y) is type(x)
    assert y.shape == ()
    assert backend.dtype_of(y) == i64
    assert backend.to_numpy(y) == 3


@pytest.mark.parametrize("dtype", FLOATS)
def test_sum_does_not_stall(backend: Backend, dtype: type[DType]) -> None:
    # bf16 은 256, f16 은 2048 에서 1 을 더해도 그대로예요
    skip_if_unsupported(backend, dtype)
    x = backend.from_numpy(np.ones((4096, 2)), dtype)
    y = backend.sum(x, axis=0, dtype=dtype)
    assert backend.dtype_of(y) == dtype
    np.testing.assert_array_equal(backend.to_numpy(y), [4096, 4096])


def test_sum_of_bool_and_int(backend: Backend) -> None:
    mask = backend.from_numpy(np.array([[True, False], [True, True]]), bool_)
    count = backend.sum(mask, axis=1, dtype=i64, keepdims=True)
    assert backend.dtype_of(count) == i64
    np.testing.assert_array_equal(backend.to_numpy(count), [[1], [2]])

    big = backend.from_numpy(np.full(4, 2**30), i32)  # 합은 i32 를 넘어요
    assert backend.to_numpy(backend.sum(big, axis=None, dtype=i64)) == 2**32


# 프리미티브가 쓸 표준 함수들. 같은 식이 백엔드마다 같은 값을 내야 해요.
STANDARD: dict[str, Callable[[Namespace[Array, object], Array, Array], Array]] = {
    "add": lambda xp, a, b: xp.add(a, b),
    "subtract": lambda xp, a, b: xp.subtract(a, b),
    "multiply": lambda xp, a, b: xp.multiply(a, b),
    "divide": lambda xp, a, b: xp.divide(a, b),
    "negative": lambda xp, a, b: xp.negative(a),
    "pow": lambda xp, a, b: xp.pow(a, b),
    "matmul": lambda xp, a, b: xp.matmul(a, xp.matrix_transpose(b)),
    "exp": lambda xp, a, b: xp.exp(a),
    "log": lambda xp, a, b: xp.log(a),
    "sqrt": lambda xp, a, b: xp.sqrt(a),
    "tanh": lambda xp, a, b: xp.tanh(a),
    "max": lambda xp, a, b: xp.max(a, axis=1, keepdims=True),
    "where": lambda xp, a, b: xp.where(xp.greater(a, b), a, b),
    "reshape": lambda xp, a, b: xp.reshape(a, (3, 2)),
    "permute_dims": lambda xp, a, b: xp.permute_dims(a, (1, 0)),
    "concat": lambda xp, a, b: xp.concat([a, b], axis=1),
    "broadcast_to": lambda xp, a, b: xp.broadcast_to(a, (4, 2, 3)),
    "slice": lambda xp, a, b: a[:, 1:],
}


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("name", STANDARD)
def test_standard_functions(backend: Backend, name: str, dtype: type[DType]) -> None:
    skip_if_unsupported(backend, dtype)
    a = np.array([[0.5, 1.0, 2.0], [1.5, 0.25, 3.0]])
    b = np.array([[1.0, 2.0, 0.5], [1.5, 2.0, 1.0]])
    f = STANDARD[name]
    y = f(backend.xp, backend.from_numpy(a, dtype), backend.from_numpy(b, dtype))
    y = backend.cast(y, dtype)
    assert backend.dtype_of(y) == dtype
    tolerance = {"f16": 2e-3, "bf16": 2e-2, "f32": 1e-6, "f64": 1e-12}[dtype.name]
    actual = backend.to_numpy(y).astype(np.float64)
    numpy = cast("Backend", load("numpy"))
    expected = f(numpy.xp, numpy.from_numpy(a, f64), numpy.from_numpy(b, f64))
    np.testing.assert_allclose(actual, numpy.to_numpy(expected), rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("draw", ["normal", "uniform"])
def test_random_is_decided_by_key(backend: Backend, draw: str) -> None:
    f = getattr(backend, draw)
    x = f(0, (100, 3))
    assert x.shape == (100, 3)
    assert backend.dtype_of(x) == f32
    np.testing.assert_array_equal(backend.to_numpy(x), backend.to_numpy(f(0, (100, 3))))
    # 이웃한 key 가 같은 수열을 몇 칸 밀어 쓴 것이면 안 돼요
    values = [set(backend.to_numpy(f(key, (100, 3))).ravel().tolist()) for key in (0, 1)]
    assert len(values[0] & values[1]) < 5
    f(2**64 - 1, (1,))


def test_random_distribution(backend: Backend) -> None:
    z = backend.to_numpy(backend.normal(0, (100_000,)))
    assert abs(z.mean()) < 0.02
    assert abs(z.std() - 1) < 0.02
    u = backend.to_numpy(backend.uniform(0, (100_000,)))
    assert u.min() >= 0
    assert u.max() < 1
    assert abs(u.mean() - 0.5) < 0.01


def test_compute_finishes_optimizer_state_too() -> None:
    mx = pytest.importorskip("mlx.core")
    backend = load("mlx")
    before = mx.get_active_memory()
    w, m = mx.zeros((8,)), mx.zeros((8,))
    for step in range(50):
        batch = mx.full((1_000_000,), float(step))  # f32 4 MB
        m = 0.9 * m + batch[:8]
        w = w - 0.1 * m
        backend.compute(w)  # m 은 넘기지 않아요
        del batch
    # m 이 배치를 붙잡고 있으면 200 MB 가 남아요
    assert mx.get_active_memory() - before < 10_000_000
    dot = io.StringIO()
    mx.export_to_dot(dot, m)
    assert "->" not in dot.getvalue()  # m 도 계산이 끝나서 남은 연산이 없어요


def test_f64_on_metal_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
    backend = load("mlx")
    with pytest.raises(TypeError, match="f64"):
        backend.from_numpy(np.ones(2), f64)
    with pytest.raises(TypeError, match="f64"):
        backend.cast(backend.from_numpy(np.ones(2), f32), f64)


def test_load_errors() -> None:
    with pytest.raises(ValueError, match="torch"):
        load("torch")  # ty: ignore[no-matching-overload]
    with pytest.raises(NotImplementedError):
        load("cupy")
