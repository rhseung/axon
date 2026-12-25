"""check: `ty check` without the errors on axis math, plus shape errors."""

import json
import subprocess
from pathlib import Path
from typing import NamedTuple

from ty import find_ty_bin

from axon.tools.checked import Checked
from axon.tools.engine import Project


class Line(NamedTuple):
    path: str
    line: int
    col: int  # from 1, in characters
    level: str
    code: str
    message: str

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}:{self.col}"
        return f"{where}: {self.level}[{self.code}] {self.message}"


def check(paths: list[str]) -> int:
    """Exit code: 1 if there are errors."""
    ty = subprocess.run(
        [find_ty_bin(), "check", "--output-format", "gitlab", *paths],
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    by_file: dict[str, list[Line]] = {str(file): [] for file in _python_files(paths)}
    for item in json.loads(ty.stdout or "[]"):
        line = _from_ty(item)
        by_file.setdefault(line.path, []).append(line)

    project = Project(Path.cwd())
    lines = [line for file, found in by_file.items() for line in _merge(project, file, found)]
    for line in sorted(lines):
        print(line)
    errors = sum(line.level == "error" for line in lines)
    print(f"Found {errors} error{'s' * (errors != 1)}" if errors else "All checks passed!")
    return ty.returncode if ty.returncode > 1 else int(errors > 0)


def _merge(project: Project, file: str, by_ty: list[Line]) -> list[Line]:
    path = Path(file).resolve()
    if path.suffix != ".py" or not path.is_file():
        return by_ty
    checked = Checked(project, path)
    source = checked.source
    kept, starts = [], []
    for line in by_ty:
        start = line.line, source.byte_column(line.line, line.col - 1, "utf-32")
        if not checked.is_axis_math(line.code, *start):
            kept.append(line)
            starts += [start] if line.level == "error" else []
    for problem in checked.problems(starts):
        at, col, *_ = problem.span
        col = source.column(at, col, "utf-32") + 1
        kept.append(Line(file, at, col, "error", "shape", problem.message))
    return kept


def _from_ty(item: dict[str, object]) -> Line:
    match item:
        case {
            "check_name": str(code),
            "description": str(text),
            "severity": str(severity),
            "location": {
                "path": str(path),
                "positions": {"begin": {"line": int(line), "column": int(col)}},
            },
        }:
            level = "warning" if severity in ("info", "minor") else "error"
            return Line(path, line, col, level, code, text.removeprefix(f"{code}: "))
    raise ValueError(f"Unexpected output from ty: {item}")


def _python_files(paths: list[str]) -> list[Path]:
    """Skips what git ignores, like ty does."""
    found = {Path(p) for p in paths if Path(p).is_file()}
    folders = [p for p in paths or ["."] if Path(p).is_dir()]
    for folder in folders:
        git = subprocess.run(
            ["git", "ls-files", "-coz", "--exclude-standard", "--", folder],
            capture_output=True,
            encoding="utf-8",
        )
        if git.returncode == 0:
            found |= {Path(name) for name in git.stdout.split("\0") if name}
        else:
            found |= {p for p in Path(folder).rglob("*.py") if ".venv" not in p.parts}
    return sorted(p for p in found if p.suffix == ".py" and p.is_file())
