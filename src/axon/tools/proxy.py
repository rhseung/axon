"""Proxy: passes LSP messages on, and adds shapes to ty's diagnostics, inlay hints and hover."""

import re
import traceback
from pathlib import Path
from typing import NamedTuple

from axon.tools.checked import Checked
from axon.tools.engine import Known, Project, Source, Span, axis_rules
from axon.tools.rpc import Message

ERROR = 1  # DiagnosticSeverity
TYPE = 1  # InlayHintKind
TYPE_BLOCK = re.compile(r"```python\n.*?\n```", re.DOTALL)
NOISE = "```python\nUnknown", "```python\ndef __"  # a drawing says more than __add__'s overloads
AXIS = re.compile(r"```python\n(\w+)@\w+")  # how ty shows an axis: `C@Linear (covariant)`


class Request(NamedTuple):
    method: str
    path: Path | None
    params: Message
    project: Project  # files when the editor asked


class Proxy:
    """`to_ty` and `to_editor` run in their own threads."""

    def __init__(self) -> None:
        self.project = Project(Path.cwd())
        self.encoding = "utf-16"
        self.requests: dict[object, Request] = {}  # by id
        self.streams: dict[object, object] = {}  # token of partial results -> request id
        self.checked: tuple[Project, dict[Path, Checked]] = self.project, {}

    def to_ty(self, message: Message) -> Message:
        try:
            return self._to_ty(message)
        except Exception:
            traceback.print_exc()
            return message

    def to_editor(self, message: Message) -> Message:
        try:
            return self._to_editor(message)
        except Exception:
            traceback.print_exc()
            return message

    # Editor -> ty

    def _to_ty(self, message: Message) -> Message:
        params = message.get("params")
        if not isinstance(params, dict):
            return message
        document = params.get("textDocument")
        path = _path(document.get("uri")) if isinstance(document, dict) else None
        method = message["method"]
        match method, document:
            case "initialize", _:
                if root := _path(params.get("rootUri")):
                    self.project = Project(root)
            case "textDocument/didOpen", {"text": str(text)} if path:
                self.project = self.project.edit(path, Source(text))
            case "textDocument/didChange", _ if path:
                source = self.project.module(path).source
                changes = params.get("contentChanges")
                for change in changes if isinstance(changes, list) else []:
                    source = self.changed(source, change)
                self.project = self.project.edit(path, source)
            case "textDocument/didClose", _ if path:
                self.project = self.project.edit(path, None)
            case "workspace/didChangeWatchedFiles", _:
                self.project = self.project.edit(self.project.root, None)
            case (
                "textDocument/diagnostic"
                | "textDocument/inlayHint"
                | "textDocument/hover"
                | "workspace/diagnostic",
                _,
            ):
                self.requests[message["id"]] = Request(str(method), path, params, self.project)
                if "partialResultToken" in params:
                    self.streams[params["partialResultToken"]] = message["id"]
                if path:  # or ty answers "unchanged" when only our part changed
                    params = {k: v for k, v in params.items() if k != "previousResultId"}
                    return {**message, "params": params}
        return message

    def changed(self, source: Source, change: object) -> Source:
        match change:
            case {
                "text": str(text),
                "range": {
                    "start": {"line": int(line), "character": int(col)},
                    "end": {"line": int(end_line), "character": int(end_col)},
                },
            }:
                start = source.offset(line + 1, col, self.encoding)
                end = source.offset(end_line + 1, end_col, self.encoding)
                return Source(source.text[:start] + text + source.text[end:])
            case {"text": str(text)}:
                return Source(text)
        raise ValueError(change)

    # ty -> editor

    def _to_editor(self, message: Message) -> Message:
        match message:
            case {"method": "$/progress", "params": {"token": token, "value": dict(value)}}:
                if token in self.streams:
                    params = {"token": token, "value": self.workspace(value)}
                    return {**message, "params": params}
            case {
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "diagnostics": list(items), **rest},
            }:
                items = self.diagnostics(self.project, _path(uri), items)
                return {**message, "params": {**rest, "uri": uri, "diagnostics": items}}
            case {"id": id, "result": result} if "method" not in message:
                if isinstance(result, dict) and "capabilities" in result:
                    self.encoding = result["capabilities"].get("positionEncoding", "utf-16")
                request = self.requests.pop(id, None)
                if request:
                    self.streams.pop(request.params.get("partialResultToken"), None)
                    return {**message, "result": self.answer(request, result)}
            case {"id": id, "error": _}:
                self.requests.pop(id, None)
        return message

    def answer(self, request: Request, result: object) -> object:
        match request.method, result:
            case "workspace/diagnostic", dict():
                return self.workspace(result)
            case "textDocument/diagnostic", {"items": list(items)}:
                items = self.diagnostics(request.project, request.path, items)
                return {**result, "items": items}
            case "textDocument/inlayHint", list():
                return self.inlay_hints(request, result)
            case "textDocument/hover", _:
                return self.hover(request, result)
        return result

    def workspace(self, report: Message) -> Message:
        """Also one part of it, sent as `$/progress`."""
        match report:
            case {"items": list(items)}:
                return {**report, "items": [self.file(file) for file in items]}
        return report

    def file(self, report: object) -> object:
        match report:
            case {"uri": uri, "items": list(items)}:  # none if "unchanged"
                items = self.diagnostics(self.project, _path(uri), items)
                return {**report, "items": items}
        return report

    def diagnostics(self, project: Project, path: Path | None, items: list[object]) -> list[object]:
        if (checked := self.check(project, path)) is None:
            return items
        kept, errors = [], []
        for item in items:
            match item:
                case {
                    "range": {"start": {"line": int(line), "character": int(col)}},
                    "severity": severity,
                }:
                    start = line + 1, checked.source.byte_column(line + 1, col, self.encoding)
                    if checked.is_axis_math(item.get("code"), *start):
                        continue
                    errors += [start] if severity == ERROR else []
            kept.append(item)
        for problem in checked.problems(errors):
            kept.append(
                {
                    "range": self.range(checked.source, problem.span),
                    "severity": ERROR,
                    "source": "ax",
                    "code": "shape",
                    "message": problem.message,
                }
            )
        return kept

    def inlay_hints(self, request: Request, items: list[object]) -> list[object]:
        if (checked := self.check(request.project, request.path)) is None:
            return items
        known = {_place(self.range(checked.source, k.span)["end"]): k for k in checked.report.known}
        broken = {p.span.end_line - 1 for p in checked.report.problems}
        out = []
        for item in items:
            match item:
                case {"kind": int(kind), "position": at, "label": label} if kind == TYPE:
                    if _text(label) == ": Unknown" and (place := _place(at)) and place[0] in broken:
                        continue  # the error says more
                    if k := known.get(_place(at)):
                        edit = {"range": {"start": at, "end": at}, "newText": f": {k.label}"}
                        edits = [edit] if k.is_hint else []
                        item = {**item, "label": _relabel(label, k), "textEdits": edits}
            out.append(item)
        return out

    def hover(self, request: Request, result: object) -> object:
        """Our blocks first, then what ty said. Only ty's type of a tensor is replaced."""
        if (checked := self.check(request.project, request.path)) is None:
            return result
        source, report = checked.source, checked.report
        match result, request.params:
            case {"contents": {"value": str(text)}, "range": {"start": start}}, _:
                pass
            case None, {"position": start}:  # ty knows nothing here
                text = ""
            case _:
                return result
        if (place := _place(start)) is None:
            return result
        line = place[0] + 1
        at = line, source.byte_column(line, place[1], self.encoding)
        rules = axis_rules(source, line)

        blocks, span = [], None
        for k in report.known:
            if k.span[:2] == at and text:
                name = source.lines[line - 1].encode()[k.span.col : k.span.end_col].decode()
                axes = re.findall(r"\w+", k.label)[1:]
                derived = [f"{axis} = {rules[axis]}" for axis in axes if axis in rules]
                blocks = ["\n".join(dict.fromkeys([f"{name}: {k.label}", *derived]))]
        if blocks:
            text = TYPE_BLOCK.sub("", text, count=1).strip().removeprefix("---").strip()
        elif (axis := AXIS.match(text)) and axis[1] in rules:
            blocks = [f"{axis[1]} = {rules[axis[1]]}"]
        for o in report.operations:
            # a wrong one shows on its operands too
            if o.span.covers(*at) or (o.is_wrong and o.whole.covers(*at)):
                blocks.append(o.drawing)
                span = o.span
        if not blocks:
            return result
        if text.startswith(NOISE):
            text = ""
        parts = [f"```python\n{block}\n```" for block in blocks]
        value = "\n---\n".join(["\n".join(parts), *([text] if text else [])])
        contents = {"kind": "markdown", "value": value}
        if isinstance(result, dict):
            return {**result, "contents": contents}
        return {"contents": contents, "range": self.range(source, span)} if span else result

    # Shapes

    def check(self, project: Project, path: Path | None) -> Checked | None:
        if path is None:
            return None
        if self.checked[0] is not project:
            self.checked = project, {}
        found = self.checked[1]
        if path not in found:
            found[path] = Checked(project, path)
        return found[path]

    def range(self, source: Source, span: Span) -> dict[str, dict[str, int]]:
        start = source.column(span.line, span.col, self.encoding)
        end = source.column(span.end_line, span.end_col, self.encoding)
        return {
            "start": {"line": span.line - 1, "character": start},
            "end": {"line": span.end_line - 1, "character": end},
        }


def _path(uri: object) -> Path | None:
    """None for unsaved files and notebook cells."""
    if not isinstance(uri, str) or not uri.startswith("file:"):
        return None
    path = Path.from_uri(uri)
    return path if path.is_dir() or path.suffix == ".py" else None


def _place(position: object) -> tuple[int, int] | None:
    match position:
        case {"line": int(line), "character": int(col)}:
            return line, col
    return None


def _text(label: object) -> str:
    parts = label if isinstance(label, list) else [{"value": label}]
    return "".join(str(p["value"]) for p in parts if isinstance(p, dict))


def _relabel(label: object, known: Known) -> list[object]:
    """Keeps ty's links on `Tensor` and `f32`."""
    parts = label if isinstance(label, list) else []
    links = {p["value"]: p for p in parts if isinstance(p, dict) and "location" in p}
    words = re.split(r"(\w+)", f": {known.label}")
    return [links.get(word, {"value": word}) for word in words if word]
