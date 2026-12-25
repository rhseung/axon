"""infer: follow the shapes through one file. Nothing in the file runs."""

from pathlib import Path

from axon.tools.engine.names import Shared
from axon.tools.engine.project import Project
from axon.tools.engine.report import Report
from axon.tools.engine.statements import Statements


def infer(project: Project, path: Path) -> Report:
    module = project.module(path)
    scope = Statements(module, {}, Report(), Shared(project))
    scope.is_module = True
    if module.source.tree is not None:
        scope.block(module.source.tree.body)
    return scope.report
