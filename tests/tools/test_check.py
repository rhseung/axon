from pathlib import Path

import pytest

from axon.tools.__main__ import main

CODE = """
import axon as ax
from axon import Tensor, f32

class A[C, F = 4 * C](ax.Fn):
    def forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, C]:
        half = "가"; T // 2
        return x.sum(T)
"""


def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], code: str
) -> tuple[int, list[str]]:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ty.toml").write_text('[rules]\ninvalid-type-form = "ignore"\n')
    (tmp_path / "model.py").write_text(code, "utf-8")
    status = main(["check", "model.py"])
    return status, capfd.readouterr().out.splitlines()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("", "", None),
        ("sum(T)", "sum(C)", "model.py:8:16: error[shape] Tensor[f32, B, T] does not match"),
        ("4 * C", "4 * D", "model.py:5:20: error[unresolved-reference]"),
        ("T // 2", "x // 2", "model.py:7:21: error[unsupported-operator]"),
        (
            "return x.sum(T)",
            "return x",
            "model.py:8:16: error[invalid-explicit-return]",
        ),  # only ty's
        ("sum(T)", "sum(C)  # ax: ignore", None),
    ],
)
def test_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    old: str,
    new: str,
    expected: str | None,
) -> None:
    status, lines = run(tmp_path, monkeypatch, capfd, CODE.replace(old, new) if old else CODE)
    if expected is None:
        assert (status, lines) == (0, ["All checks passed!"])
    else:
        assert status == 1
        assert lines[0].startswith(expected)
        assert lines[1:] == ["Found 1 error"]
