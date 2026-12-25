"""Checked: our findings for one file, to merge with ty's."""

from collections.abc import Collection
from pathlib import Path

from axon.tools.engine import Problem, Project, axis_math, infer


class Checked:
    def __init__(self, project: Project, path: Path) -> None:
        self.source = project.module(path).source
        self.report = infer(project, path)
        self._axis_math = axis_math(self.source)

    def is_axis_math(self, code: object, line: int, col: int) -> bool:
        """ty's error on `4 * C`, which is fine in axon. `col` is in UTF-8 bytes."""
        return code == "unsupported-operator" and any(s.covers(line, col) for s in self._axis_math)

    def problems(self, by_ty: Collection[tuple[int, int]]) -> list[Problem]:
        """Without lines marked `# ax: ignore` and what ty already reports there."""
        return [
            p
            for p in self.report.problems
            if "# ax: ignore" not in self.source.lines[p.span.end_line - 1]
            and not any(p.span.covers(*start) for start in by_ty)
        ]
