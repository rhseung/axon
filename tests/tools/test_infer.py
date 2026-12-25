from pathlib import Path
from textwrap import dedent, indent

from axon.tools.engine import Project, Report, Source, axis_rules, infer

HEAD = """
import axon as ax
from axon import DType, Tensor, f32, i64

class Linear[I, O](ax.Fn):
    W: Tensor[f32, I, O]

    def forward[*S](self, x: Tensor[f32, *S, I]) -> Tensor[f32, *S, O]: ...

class MLP[C, F = 4 * C](ax.Fn):
    def __init__(self, *, layers: int = 1) -> None:
        self.up, self.down = Linear[C, F](), Linear[F, C]()
        self.blocks = [Linear[C, C]() for _ in range(layers)]

    def forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]: ...
"""


def run(tmp_path: Path, code: str) -> tuple[dict[str, str], list[str]]:
    """Last known label of each name in `code`, and the messages."""
    report, source = report_of(tmp_path, HEAD + dedent(code))
    labels = {}
    for known in report.known:
        line = source.lines[known.span.line - 1].encode()
        labels[line[known.span.col : known.span.end_col].decode()] = known.label
    return labels, [p.message for p in report.problems]


def report_of(tmp_path: Path, text: str) -> tuple[Report, Source]:
    file = tmp_path / "model.py"
    file.write_text(text, "utf-8")
    project = Project(tmp_path)
    return infer(project, file), project.module(file).source


def body(tmp_path: Path, code: str) -> tuple[dict[str, str], list[str]]:
    """`code` inside a method of Net[C] with x: (B, T, C) and b: (C,)."""
    method = """
    class Net[C](ax.Fn):
        def __init__(self) -> None:
            self.mlp = MLP[C]()

        def forward[B, T, S = T](self, x: Tensor[f32, B, T, C], b: Tensor[f32, C], n: int):
    """
    return run(tmp_path, dedent(method) + indent(dedent(code), " " * 8))


def test_reductions_by_name_and_position(tmp_path: Path) -> None:
    labels, problems = body(
        tmp_path,
        """
        a = x.sum(T)
        c = x.sum(-1)
        d = x.sum(T, keep=True)
        e = x.sum()
        """,
    )
    assert labels["a"] == "Tensor[f32, B, C]"
    assert labels["c"] == "Tensor[f32, B, T]"
    assert labels["d"] == "Tensor[f32, B, 1, C]"
    assert labels["e"] == "Tensor[f32]"
    assert not problems


def test_broadcast(tmp_path: Path) -> None:
    labels, problems = body(
        tmp_path,
        """
        y = b + x * 2 * T**0.5
        z = x + x.sum(T)
        """,
    )
    assert labels["y"] == "Tensor[f32, B, T, C]"
    assert "z" not in labels
    assert problems == ["cannot broadcast (B, T, C) + (B, C) as (1, B, C), axis 1: T != B"]


def test_missing_axis(tmp_path: Path) -> None:
    _, problems = body(tmp_path, "x.sum(T).sum(T)")
    assert len(problems) == 1


def test_call_uses_the_callers_names(tmp_path: Path) -> None:
    labels, problems = body(
        tmp_path,
        """
        h = self.mlp(x)
        u = self.mlp.up(x)
        w = self.mlp.down.W
        v = Linear[C, 4 * C]()(x)
        self.mlp.down(x)
        """,
    )
    assert labels["h"] == "Tensor[f32, B, T, C]"
    assert labels["u"] == "Tensor[f32, B, T, F]"
    assert labels["w"] == "Tensor[f32, F, C]"
    assert labels["v"] == "Tensor[f32, B, T, O]"
    assert len(problems) == 1
    assert problems == ["Linear[F, C]: x (B, T, C), expected (*S, F)"]


def test_return_and_hints(tmp_path: Path) -> None:
    _, problems = run(
        tmp_path,
        """
        def ok[B, K](x: Tensor[f32, B, K]) -> Tensor[f32, B]:
            y: Tensor[f32, K] = x.sum(B)
            return x.sum(K)

        def bad[B, K](x: Tensor[f32, B, K]) -> Tensor[f32, B]:
            y: Tensor[f32, K] = x.sum(K)
            return x.sum(B)

        def pair[B, K](x: Tensor[f32, B, K]) -> tuple[Tensor[f32, K], Tensor[f32, K]]:
            return x.sum(B), x.sum(K)
        """,
    )
    assert problems == [
        "y (B,), expected (K,)",
        "return (K,), expected (B,)",
        "return[1] (B,), expected (K,)",
    ]


def test_default_axis(tmp_path: Path) -> None:
    labels, _ = run(
        tmp_path,
        """
        class Scores(ax.Fn):
            def forward[B, T, S = T](self, x: Tensor[f32, B, T]) -> Tensor[f32, B, T, S]: ...

        def f[N, L](x: Tensor[f32, N, L]):
            y = Scores()(x)
        """,
    )
    assert labels["y"] == "Tensor[f32, N, L, S]"


def test_sizes(tmp_path: Path) -> None:
    labels, problems = run(
        tmp_path,
        """
        class Head[D, K](ax.Fn):
            def __init__(self) -> None:
                self.fc = Linear[D, K]()

        model = Head[784, 10]()

        def f[B](x: Tensor[f32, B, 784], z: Tensor[f32, B, 783]):
            y = model.fc(x)
            model.fc(z)
        """,
    )
    assert labels["y"] == "Tensor[f32, B, K=10]"
    assert len(problems) == 1


def test_generic_dtype_and_star(tmp_path: Path) -> None:
    labels, problems = run(
        tmp_path,
        """
        def f[D: DType, *S, K, J](x: Tensor[D, *S, K], b: Tensor[D, K], c: Tensor[D, J, K]):
            y = x * x + b
            z = x.sum(K)
            p = x + c
            q = x.sum(0)
            m = x.where(x > 0, 0)
            r = x.astype(D)
            t = m.astype(f32)
        """,
    )
    assert labels["m"] == labels["r"] == "Tensor[D, *S, K]"
    assert labels["t"] == "Tensor[f32, *S, K]"
    assert labels["y"] == "Tensor[D, *S, K]"
    assert labels["z"] == "Tensor[D, *S]"
    assert not {"p", "q"} & labels.keys()  # depends on what *S is
    assert not problems


def test_reshape_and_transpose(tmp_path: Path) -> None:
    labels, problems = body(
        tmp_path,
        """
        y = x.transpose(T, C)
        z = y.transpose(-1, 0)
        r = x.reshape(T, B, C)
        h = x.reshape(B, 28, 28)
        k = x.reshape(B, 2 * T, C)
        l = x.reshape(B, -1)
        """,
    )
    assert labels["y"] == "Tensor[f32, B, C, T]"
    assert labels["z"] == "Tensor[f32, T, C, B]"
    assert labels["r"] == "Tensor[f32, T, B, C]"
    assert labels["h"] == "Tensor[f32, B, 28, 28]"
    assert not {"k", "l"} & labels.keys()
    assert not problems


def test_attention(tmp_path: Path) -> None:
    labels, problems = run(
        tmp_path,
        """
        class Attention[C, N, K = C // N](ax.Fn):
            def __init__(self) -> None:
                self.q, self.k, self.v = Linear[C, C](), Linear[C, C](), Linear[C, C]()

            def forward[B, T, S = T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]:
                q = self.q(x).reshape(B, T, N, K).transpose(T, N)
                k = self.k(x).reshape(B, S, N, K).transpose(S, N)
                v = self.v(x).reshape(B, S, N, K).transpose(S, N)
                att = (q @ k.transpose(S, K) / K**0.5).softmax(S)
                bad = q @ k
                return (att @ v).transpose(N, T).reshape(B, T, C)
        """,
    )
    assert labels["att"] == "Tensor[f32, B, N, T, S]"
    assert problems == ["cannot multiply (B, N, T, K) @ (B, N, S, K): K != S"]


def test_bounds(tmp_path: Path) -> None:
    labels, problems = run(
        tmp_path,
        """
        from axon import Bool, Float

        def f[F: Float, M: Bool, B, K](
            x: Tensor[F, B, K], w: Tensor[DType, B, K], m: Tensor[M, B, K]
        ):
            y = x / 2
            z = w.sum(K)
            v = m.max(K)
        """,
    )
    assert labels["y"] == "Tensor[F, B, K]"
    assert labels["z"] == "Tensor[DType, B]"
    assert labels["v"] == "Tensor[M, B]"
    assert not problems


def test_branches_and_loops(tmp_path: Path) -> None:
    labels, problems = body(
        tmp_path,
        """
        if n:
            same, other = x, x
        else:
            same, other = x + b, b
        s = same
        o = other
        for layer in self.mlp.blocks:
            h = x = layer(x)
        kept = x
        y = x
        for _ in range(n):
            y = y.sum(-1)
            z = y
        if n:
            return x
        elif n > 1:
            r = b
        else:
            raise ValueError
        last = r
        """,
    )
    assert labels["s"] == labels["kept"] == labels["h"] == "Tensor[f32, B, T, C]"
    assert labels["last"] == "Tensor[f32, C]"
    assert not {"o", "z"} & labels.keys()
    assert not problems


def test_unknown_is_silent(tmp_path: Path) -> None:
    labels, problems = body(
        tmp_path,
        """
        axes = (B, T)
        a = x.sum(axes[n])
        c = x.no_such_op(T)
        try:
            x = b
        except ValueError:
            d = x
        e = x
        x += b
        f = x
        """,
    )
    assert not set("acdef") & labels.keys()
    assert not problems


def test_imports(tmp_path: Path) -> None:
    (tmp_path / "layers").mkdir()
    (tmp_path / "layers/__init__.py").write_text("from .linear import Linear as Dense\n")
    (tmp_path / "layers/linear.py").write_text(HEAD)
    for load, name in [
        ("import layers", "layers.Dense"),
        ("from layers import Dense", "Dense"),
        ("from layers import linear as m", "m.Linear"),
    ]:
        code = f"""
        import axon
        {load}

        class Wide[C](MLP[C]):
            def __init__(self) -> None:
                super().__init__()
                self.fc = {name}[C, C]()

        def f[B, C](x: axon.Tensor[axon.f32, B, C]):
            wide = Wide[C]()
            y = wide.fc(x)
            z = wide.up(x)
        """
        labels, problems = run(tmp_path, code)
        assert labels["y"] == "Tensor[f32, B, C]"
        assert labels["z"] == "Tensor[f32, B, F]"
        assert not problems


def test_half_typed_line(tmp_path: Path) -> None:
    labels, _ = body(
        tmp_path,
        """
        a = x.sum(T)
        x.
        c = a
        """,
    )
    assert labels["c"] == "Tensor[f32, B, C]"


def test_unsaved_text(tmp_path: Path) -> None:
    file = tmp_path / "model.py"
    file.write_text(HEAD)
    saved = Project(tmp_path)
    code = HEAD + "\ndef f[B, K](x: Tensor[f32, B, K]): ..."
    edited = saved.edit(file, Source(code))
    assert infer(edited, file).known[-1].label == "Tensor[f32, B, K]"
    assert len(infer(saved, file).known) == len(infer(edited.edit(file, None), file).known)


def test_columns_after_korean() -> None:
    source = Source('x = "가😀"; y')
    column = len(source.text[:-1].encode())
    assert [source.column(1, column, e) for e in ("utf-8", "utf-16", "utf-32")] == [15, 11, 10]
    for encoding, col in (("utf-8", 15), ("utf-16", 11), ("utf-32", 10)):
        assert source.byte_column(1, col, encoding) == column


def test_operations(tmp_path: Path) -> None:
    code = """
    class Net[C, F = 4 * C](ax.Fn):
        def forward[B, T, *S](self, x: Tensor[f32, B, T, C], r: Tensor[f32, *S, C]):
            y = MLP[C]()(x)
            z = (x  # +
                + r)
            w = Linear[C, F]()(r)
            s = (x) * x.sum(-1)
            q = 2 * x
    """
    report, _ = report_of(tmp_path, HEAD + dedent(code))
    drawings = [o.drawing for o in report.operations]
    assert drawings == [
        "(B, T, C) -> (B, T, C)",
        "(*S, C) -> (*S, F)",
        "(B, T, C) -> (B, T)",
        "  B, T, C\n* 1, B, T\n        ^ C != T",
        "        2\n* B, T, C\n---------\n  B, T, C",
    ]


def test_axis_rules(tmp_path: Path) -> None:
    code = """
    class A[C, N, K = C // N](ax.Fn):
        def f[B, T, S = T](self): ...
        def g[K](self): ...
    """
    _, source = report_of(tmp_path, dedent(code))
    assert axis_rules(source, 3) == {"K": "C // N", "S": "T"}
    assert axis_rules(source, 4) == {}
    assert axis_rules(source, 1) == {}
