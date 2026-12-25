import importlib

import pytest

MODULES = [
    "axon",
    "axon._core.dtype",
    "axon._core.shape",
    "axon._core.tensor",
    "axon._core.spec",
    "axon._core.exact",
    "axon._core.binding",
    "axon._core.fn",
    "axon._core.op",
    "axon._core.primitive",
    "axon._core.ops",
    "axon._core.autodiff",
    "axon._core.rng",
    "axon._core.backend",
    "axon.net",
    "axon.net.init",
    "axon.optim",
    "axon.optim.sched",
    "axon.data",
    "axon.io",
    "axon.testing",
    "axon.testing.check_grad",
    "axon.net.affine",
    "axon.net.linear",
    "axon.optim.adamw",
    "axon.optim.sched.warmup_cosine",
    "axon.tools.engine",
    "axon.tools.__main__",
]


@pytest.mark.parametrize("name", MODULES)
def test_imports(name: str) -> None:
    importlib.import_module(name)


def test_ax_command() -> None:
    from axon.tools.__main__ import main

    assert main(["check"]) == 0
