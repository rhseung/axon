"""Project: finds and parses the files that a file imports. Runs none of them."""

import ast
from collections.abc import Iterator
from pathlib import Path

import axon
from axon.tools.engine.source import Source

AXON = Path(axon.__file__).parent


class Module:
    """One file and its top-level names."""

    def __init__(self, project: Project, path: Path, source: Source) -> None:
        self.project, self.path, self.source = project, path, source
        self.defs: dict[str, list[ast.stmt]] = {}
        for stmt in _top_level(source.tree.body if source.tree else []):
            for name in _names(stmt):
                self.defs.setdefault(name, []).append(stmt)

    @property
    def is_package(self) -> bool:
        return self.path.name == "__init__.py"

    def imported(self, stmt: ast.Import | ast.ImportFrom, name: str) -> tuple[Module, str] | Module:
        """What `name` means after `stmt`: a module, or a name in a module."""
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.asname == name:
                    return self.project.find(alias.name, self.path)
                if alias.asname is None and alias.name.split(".")[0] == name:
                    return self.project.find(name, self.path)
            raise LookupError(name)
        original = next(a.name for a in stmt.names if (a.asname or a.name) == name)
        if stmt.level:
            folder = self.path.parents[stmt.level - 1]
            base = self.project.at(folder.joinpath(*(stmt.module or "").split(".")))
        else:
            base = self.project.find(stmt.module or "", self.path)
        return base.submodule(original) if original not in base.defs else (base, original)

    def submodule(self, name: str) -> Module:
        if not self.is_package:
            raise LookupError(name)
        return self.project.at(self.path.parent / name)


class Project:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.open: dict[Path, Source] = {}  # unsaved text from the editor
        self._modules: dict[Path, tuple[Source | int, Module]] = {}

    def module(self, path: Path) -> Module:
        path = path.resolve()
        version = self.open.get(path) or path.stat().st_mtime_ns
        cached = self._modules.get(path)
        if cached is None or cached[0] != version:
            source = version if isinstance(version, Source) else Source(path.read_text("utf-8"))
            cached = self._modules[path] = version, Module(self, path, source)
        return cached[1]

    def at(self, path: Path) -> Module:
        """`net/linear` -> net/linear.py or net/linear/__init__.py"""
        for file in (path / "__init__.py", path.with_name(f"{path.name}.py")):
            if file.is_file():
                return self.module(file)
        raise LookupError(path)

    def find(self, name: str, importer: Path) -> Module:
        """`axon.net` -> its file. Only axon and the project's own files are read."""
        for root in self._roots(name, importer):
            try:
                return self.at(root.joinpath(*name.split(".")))
            except LookupError:
                continue
        raise LookupError(name)

    def _roots(self, name: str, importer: Path) -> Iterator[Path]:
        if name.split(".")[0] == "axon":
            yield AXON.parent
            return
        package = importer.parent
        while (package / "__init__.py").is_file():
            package = package.parent
        yield from (package, self.root, self.root / "src")


def _top_level(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Also inside `if TYPE_CHECKING:` and `try:`."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, (ast.If, ast.Try)):
            yield from _top_level([*stmt.body, *stmt.orelse])


def _names(stmt: ast.stmt) -> Iterator[str]:
    match stmt:
        case ast.ClassDef() | ast.FunctionDef():
            yield stmt.name
        case ast.Import():
            yield from (a.asname or a.name.split(".")[0] for a in stmt.names)
        case ast.ImportFrom():
            yield from (a.asname or a.name for a in stmt.names)
        case ast.Assign() | ast.AnnAssign() | ast.AugAssign() | ast.For() | ast.With():
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    yield node.id
