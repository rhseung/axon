"""Talks to `ax-ty server` like an editor."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from axon.tools.rpc import Message, read, write

CODE = """
import axon as ax
from axon import Tensor, f32

class A[C, F = 4 * C](ax.Fn):
    def forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, C]:
        n = len("가😀"); s = x.sum(T)
        bad: int = "a"
        return s
"""


class Editor:
    def __init__(self, root: Path) -> None:
        (root / "ty.toml").write_text('[rules]\ninvalid-type-form = "ignore"\n')
        self.file = root / "model.py"
        self.file.write_text(CODE, "utf-8")
        self.document = {"uri": self.file.as_uri()}
        self.server = subprocess.Popen(
            [Path(sys.executable).with_name("ax-ty"), "server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=root,
        )
        self.id, self.version = 0, 1
        self.lines: list[str] = [*CODE.splitlines()]
        folders = [{"uri": root.as_uri(), "name": "test"}]
        options = {"diagnosticMode": "workspace"}
        self.ask(
            "initialize",
            rootUri=root.as_uri(),
            workspaceFolders=folders,
            initializationOptions=options,
            capabilities={
                "textDocument": {"diagnostic": {}, "hover": {"contentFormat": ["markdown"]}}
            },
        )
        self.tell("initialized")
        document = {**self.document, "languageId": "python", "version": 1, "text": CODE}
        self.tell("textDocument/didOpen", textDocument=document)

    def tell(self, method: str, **params: object) -> None:
        assert self.server.stdin
        write(self.server.stdin, {"jsonrpc": "2.0", "method": method, "params": params})

    def ask(self, method: str, **params: object) -> object:
        assert self.server.stdin and self.server.stdout
        self.id += 1
        message: Message = {"jsonrpc": "2.0", "id": self.id, "method": method}
        if params:
            message["params"] = params
        write(self.server.stdin, message)
        while answer := read(self.server.stdout):
            if answer.get("id") == self.id and "method" not in answer:
                return answer["result"]
        raise EOFError

    def replace(self, line: int, start: int, end: int, text: str) -> None:
        where = {
            "start": {"line": line, "character": start},
            "end": {"line": line, "character": end},
        }
        self.version += 1
        old = self.lines[line].encode("utf-16-le")
        new = old[: 2 * start] + text.encode("utf-16-le") + old[2 * end :]
        self.lines[line] = new.decode("utf-16-le")
        self.tell(
            "textDocument/didChange",
            textDocument={**self.document, "version": self.version},
            contentChanges=[{"range": where, "text": text}],
        )

    def hover(self, code: str, at: str) -> str:
        """Over `at` inside `code`, which is on one line."""
        line = next(i for i, text in enumerate(self.lines) if code in text)
        head = self.lines[line]
        col = len(head[: head.index(code) + code.index(at)].encode("utf-16-le")) // 2
        where = {"line": line, "character": col}
        match self.ask("textDocument/hover", textDocument=self.document, position=where):
            case {"contents": {"value": str(text)}}:
                return text
            case answer:
                raise AssertionError(answer)

    def errors(self) -> list[object]:
        match self.ask("textDocument/diagnostic", textDocument=self.document):
            case {"items": list(items)}:
                return _codes(items)
        raise AssertionError

    def hints(self) -> dict[int, str]:
        """Line -> last type hint."""
        everything = {
            "start": {"line": 0, "character": 0},
            "end": {"line": 99, "character": 0},
        }
        out = {}
        hints = self.ask("textDocument/inlayHint", textDocument=self.document, range=everything)
        assert isinstance(hints, list)
        for hint in hints:
            if hint["kind"] == 1:
                out[hint["position"]["line"]] = "".join(part["value"] for part in hint["label"])
        return out


def _codes(items: list[object]) -> list[object]:
    return [d["code"] for d in items if isinstance(d, dict) and d["severity"] == 1]


@pytest.fixture
def editor(tmp_path: Path) -> Iterator[Editor]:
    editor = Editor(tmp_path)
    yield editor
    editor.ask("shutdown")
    editor.tell("exit")
    assert editor.server.wait(10) == 0


def test_shapes_while_editing(editor: Editor) -> None:
    assert editor.errors() == ["invalid-assignment"]  # not `4 * C`
    assert editor.hints()[6] == ": Tensor[f32, B, C]"
    s = CODE.splitlines()[6].index("s =") + 1  # 😀 is 2 columns in UTF-16
    t = s + len("s = x.sum(")
    editor.replace(6, t, t + 1, "C")
    assert editor.hints()[6] == ": Tensor[f32, B, T]"
    assert editor.errors() == ["invalid-assignment", "shape"]
    editor.replace(6, t, t + 1, "")
    editor.replace(6, t - 1, t, "")  # x.sum)
    assert "unsupported-operator" not in editor.errors()


def test_hover(editor: Editor) -> None:
    line = CODE.splitlines()[7]
    assert editor.hover("s = x", "s") == "```python\ns: Tensor[f32, B, C]\n```"
    total = editor.hover("x.sum(T)", "sum")
    assert total.startswith("```python\n(B, T, C) → (B, C)\n```\n---\n")
    assert "def sum" in total  # ty's part stays
    assert editor.hover("F = 4", "F").startswith("```python\nF = 4 * C\n```\n---\n")
    assert "def forward" in editor.hover("def forward", "forward")

    editor.replace(7, 0, len(line), "        bad = x + s")
    drawing = "```python\n  B, T, C\n+    B, C\n     ^ T ≠ B\n```"
    assert editor.hover("x + s", "+").startswith(drawing)
    assert editor.hover("x + s", "s").endswith(drawing)
    assert 7 not in editor.hints()  # not `Unknown` next to the error


def test_other_types_stay(editor: Editor) -> None:
    editor.replace(6, 0, len(CODE.splitlines()[6]) + 1, "        n = len([1])")
    assert editor.hints()[6] == ": int"


def test_closed_files(editor: Editor) -> None:
    other = editor.file.with_name("other.py")
    other.write_text(CODE.replace("sum(T)", "sum(C)"), "utf-8")
    editor.tell("workspace/didChangeWatchedFiles", changes=[{"uri": other.as_uri(), "type": 1}])
    match editor.ask("workspace/diagnostic", previousResultIds=[]):
        case {"items": list(files)}:
            found = {file["uri"]: _codes(file["items"]) for file in files}
            assert found[other.as_uri()] == ["invalid-assignment", "shape"]
        case answer:
            pytest.fail(str(answer))


def test_other_commands_go_to_ty() -> None:
    command = [Path(sys.executable).with_name("ax-ty"), "--version"]
    assert subprocess.run(command, capture_output=True, text=True).stdout.startswith("ty ")
