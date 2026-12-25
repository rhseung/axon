from importlib.util import find_spec
from typing import cast

import pytest

from axon._core.backend import Backend, load


@pytest.fixture(params=["numpy", "mlx"])
def backend(request: pytest.FixtureRequest) -> Backend:
    if find_spec(request.param) is None:
        pytest.skip(f"{request.param} not installed")
    return cast("Backend", load(request.param))
