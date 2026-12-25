"""공통 fixture. backend 를 받는 테스트는 설치된 백엔드마다 한 번씩 돌아요."""

from importlib.util import find_spec
from typing import cast

import pytest

from axon._core.backend import Backend, load


@pytest.fixture(params=["numpy", "mlx"])
def backend(request: pytest.FixtureRequest) -> Backend:
    if find_spec(request.param) is None:
        pytest.skip(f"{request.param} 가 설치되지 않았어요")
    return cast("Backend", load(request.param))
