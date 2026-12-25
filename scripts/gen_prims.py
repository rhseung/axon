"""Generate the parts of `_core` that follow from the Op classes in `_core/ops/`.

uv run scripts/gen_prims.py          # write
uv run scripts/gen_prims.py --check  # fail if out of date (CI)
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CORE = ROOT / "src/axon/_core"
PROBES = ROOT / "tests/typing_probes.py"

# Op -> dunder, symbol, dtypes of `D`, int {symbol} int
OPERATORS = {
    "Add": ("add", "+", "DType", "i64"),
    "Sub": ("sub", "-", "number", "i64"),
    "Mul": ("mul", "*", "DType", "i64"),
    "Div": ("truediv", "/", "floating", "f32"),
    "Pow": ("pow", "**", "floating", None),
}
COMPARISONS = {
    "Eq": ("eq", "=="),
    "Ne": ("ne", "!="),
    "Lt": ("lt", "<"),
    "Le": ("le", "<="),
    "Gt": ("gt", ">"),
    "Ge": ("ge", ">="),
}
SIGNS = {"Neg": ("neg", "-")}
ELEMENTWISE = {"Exp", "Log", "Sqrt", "Tanh"}
INTERNAL = {"CrossEntropy", "ScatterAdd"}  # only a slot
# Op -> (dtype of x, dtype of y), ...
REDUCTIONS = {
    "Sum": [("bool_", "i64"), ("D: DType", "D")],
    "Max": [("D: DType", "D")],
    "Mean": [("D: floating", "D"), ("D: integer | bool_", "f32")],
    "Var": [("D: floating", "D")],
}

# {name} is add or radd
MASK_NUMBER = """
    @overload
    def __{name}__(self: Tensor[bool_, *S], other: int, /) -> Tensor[i64, *S]: ...
    @overload
    def __{name}__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
"""
INT_NUMBER = """
    @overload
    def __{name}__[I: integer | bool_](self: Tensor[I, *S], other: int, /) -> Tensor[f32, *S]: ...
    @overload
    def __{name}__(self: Tensor[bool_, *S], other: float, /) -> Tensor[f32, *S]: ...
"""
INT_INT = """
    @overload
    def __{name}__[I: integer | bool_, J: integer | bool_, *R, *O](self: Tensor[I, *S], other: Tensor[J, *R], /) -> Tensor[f32, *O]: ...
"""  # noqa: E501

OPERATOR = """
    @overload
    def __{name}__[D: {bound}](self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /) -> Tensor[D, *S]: ...
    @overload  # (B, K) {symbol} (K,)
    def __{name}__[D: {bound}, A, *R](self: Tensor[D, A, *R], other: Tensor[D, *R] | Tensor[bool_, *R], /) -> Tensor[D, A, *R]: ...
    @overload  # (K,) {symbol} (B, K)
    def __{name}__[D: {bound}, A, *R](self: Tensor[D, *R], other: Tensor[D, A, *R] | Tensor[bool_, A, *R], /) -> Tensor[D, A, *R]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __{name}__[D: {bound}, *R, *O](self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /) -> Tensor[D, *O]: ...
    @overload
    def __{name}__[D: {other}, *R, *O](self: Tensor[bool_, *S], other: Tensor[D, *R], /) -> Tensor[D, *O]: ...
"""  # noqa: E501
BODY = """
    def __{name}__[D: DType, E: DType, *R, *O](self, other: Tensor[D, *R] | float, /) -> Tensor[E, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return {slot}.op()(self, lifted)
"""  # noqa: E501
REFLECTED = """
    @overload
    def __r{name}__[D: {bound}](self: Tensor[D, *S], other: float, /) -> Tensor[D, *S]: ...
"""
REFLECTED_BODY = """
    def __r{name}__[D: {all}](self{me}, other: float, /) -> Tensor[D, *S]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            return NotImplemented

        return {slot}.op()(lifted, self)

    def __i{name}__(self, other: Never, /) -> Never:  # else Python runs x = x {symbol} y
        raise TypeError("Tensor is immutable")
"""

COMPARISON = """
    @overload
    def __{name}__[D: DType](self: Tensor[D, *S], other: Tensor[D, *S] | Tensor[bool_, *S] | float, /) -> Tensor[bool_, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __{name}__[D: DType, *R, *O](self: Tensor[D, *S], other: Tensor[D, *R] | Tensor[bool_, *R], /) -> Tensor[bool_, *O]: ...
    @overload
    def __{name}__[D: number, *R, *O](self: Tensor[bool_, *S], other: Tensor[D, *R], /) -> Tensor[bool_, *O]: ...
    def __{name}__[D: DType, *R, *O]({ignore}
        self, other: Tensor[D, *R] | float, /) -> Tensor[bool_, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            {mismatch}

        return {slot}.op()(self, lifted)
"""  # noqa: E501
EQUALITY = {"eq", "ne"}  # Python answers False or True instead of an error

SIGN = """
    def __{name}__[N: number](self: Tensor[N, *S]) -> Tensor[N, *S]:
        return {slot}.op()(self)
"""

UNARY = """
    def {slot}[F: floating](self: Tensor[F, *S]) -> Tensor[F, *S]:
        return {slot}.op()(self)
"""

REDUCTION = """
    @overload
    def {slot}[{params}](self: Tensor[{x}, *S]) -> Tensor[{y}]: ...
    @overload  # ty can't drop an axis, so *O is unknown
    def {slot}[{params}*O](self: Tensor[{x}, *S], axis: int | TypeVar | None = None, *, keep: bool = False) -> Tensor[{y}, *O]: ...
"""  # noqa: E501
REDUCTION_BODY = """
    def {slot}[D: DType, *O](self, axis: int | TypeVar | None = None, *, keep: bool = False) -> Tensor[D, *O]:
        return {slot}.op(axis, keep=keep)(self)
"""  # noqa: E501

# Op -> method, probe
METHODS = {
    "ArgMax": (
        """
    def argmax[*O](self, axis: int | TypeVar, *, keep: bool = False) -> Tensor[i64, *O]:
        return argmax.op(axis, keep=keep)(self)
""",
        """
def argmax[DT: DType, B, K](x: Tensor[DT, B, K]) -> Tensor[i64, B]:
    x.argmax(-1, keep=True)
    return x.argmax(K)
""",
    ),
    "AsType": (
        """
    def astype[D: DType](self, dtype: type[D]) -> Tensor[D, *S]:
        return astype.op(dtype)(self)
""",
        """
def astype[DT: DType, B](x: Tensor[DT, B]) -> None:
    assert_type(x.astype(f32), Tensor[f32, B])
""",
    ),
    "Concat": (
        """
    def concat[*R, *O](self, other: Tensor[DT, *R], axis: int | TypeVar) -> Tensor[DT, *O]:
        return concat.op(axis)(self, other)
""",
        """
def concat[DT: DType, B, T, S, U](x: Tensor[DT, B, T], y: Tensor[DT, B, S]) -> Tensor[DT, B, U]:
    x.concat(y, -1)
    return x.concat(y, T)
""",
    ),
    "Detach": (
        """
    def detach(self) -> Tensor[DT, *S]:
        return detach.op()(self)
""",
        """
def detach[DT: DType, B](x: Tensor[DT, B]) -> None:
    assert_type(x.detach(), Tensor[DT, B])
""",
    ),
    "MatMul": (
        """
    @overload  # x @ W
    def __matmul__[F: floating, *B, M, K, N](self: Tensor[F, *B, M, K], other: Tensor[F, K, N], /) -> Tensor[F, *B, M, N]: ...
    @overload
    def __matmul__[F: floating, *B, M, K, N](self: Tensor[F, *B, M, K], other: Tensor[F, *B, K, N], /) -> Tensor[F, *B, M, N]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def __matmul__[F: floating, *R, *O](self: Tensor[F, *S], other: Tensor[F, *R], /) -> Tensor[F, *O]: ...
    def __matmul__[D: DType, *R, *O](self, other: Tensor[D, *R], /) -> Tensor[D, *O]:
        if not isinstance(other, Tensor):
            return NotImplemented

        return matmul.op()(self, other)

    def __imatmul__(self, other: Never, /) -> Never:  # else Python runs x = x @ y
        raise TypeError("Tensor is immutable")
""",  # noqa: E501
        """
def matmul[F: floating, B, T, K, N, M](
    x: Tensor[F, B, K], w: Tensor[F, K, N], q: Tensor[F, B, N, T, K], k: Tensor[F, B, N, K, M]
) -> None:
    assert_type(x @ w, Tensor[F, B, N])
    assert_type(q @ w, Tensor[F, B, N, T, N])
    q @ k
""",
    ),
    "Reshape": (
        """
    def reshape[*O](self, *shape: int | TypeVar) -> Tensor[DT, *O]:
        return reshape.op(*shape)(self)
""",
        """
def reshape[DT: DType, B, K, *S](x: Tensor[DT, *S, B, K]) -> Tensor[DT, *S, K, B]:
    return x.reshape(*S, K, B)
""",
    ),
    "Softmax": (
        """
    def softmax[F: floating](self: Tensor[F, *S], axis: int | TypeVar) -> Tensor[F, *S]:
        return softmax.op(axis)(self)
""",
        """
def softmax[F: floating, B, K](x: Tensor[F, B, K]) -> None:
    assert_type(x.softmax(K), Tensor[F, B, K])
""",
    ),
    "Split": (
        """
    def split[*O](self, axis: int | TypeVar, sizes: tuple[int | TypeVar, ...]) -> tuple[Tensor[DT, *O], ...]:
        return split.op(axis, sizes)(self)
""",  # noqa: E501
        """
def split[DT: DType, B, K, M, N](x: Tensor[DT, B, K]) -> Tensor[DT, B, M]:
    a, _ = x.split(K, (M, N))
    return a
""",
    ),
    "Take": (
        """
    def take[*I, *O](self, idx: Tensor[i64, *I] | Tensor[i32, *I], axis: int | TypeVar) -> Tensor[DT, *O]:
        return take.op(axis)(self, idx)
""",  # noqa: E501
        """
def take[DT: DType, V, C, B, T](x: Tensor[DT, V, C], idx: Tensor[i64, B, T]) -> Tensor[DT, B, T, C]:
    return x.take(idx, V)
""",
    ),
    "Transpose": (
        """
    def transpose[*O](self, a: int | TypeVar, b: int | TypeVar) -> Tensor[DT, *O]:
        return transpose.op(a, b)(self)
""",
        """
def transpose[DT: DType, B, K](x: Tensor[DT, B, K]) -> Tensor[DT, K, B]:
    x.transpose(-1, -2)
    return x.transpose(B, K)
""",
    ),
    "Where": (
        """
    @overload
    def where(self, cond: Tensor[bool_, *S], other: Tensor[DT, *S] | float) -> Tensor[DT, *S]: ...
    @overload  # other shapes: *O is unknown to ty, ax check knows it
    def where[*C, *R, *O](self, cond: Tensor[bool_, *C], other: Tensor[DT, *R] | float) -> Tensor[DT, *O]: ...
    def where[*C, *R, *O](self, cond: Tensor[bool_, *C], other: Tensor[DT, *R] | float) -> Tensor[DT, *O]:
        lifted = self._lift(other)
        if isinstance(lifted, NotImplementedType):
            raise TypeError(f"where: other {type(other).__name__}, expected Tensor or number")

        return where.op()(self, cond, lifted)
""",  # noqa: E501
        """
def where[DT: DType, B, K](x: Tensor[DT, B, K], b: Tensor[DT, K], m: Tensor[bool_, B, K]) -> None:
    assert_type(x.where(m, x), Tensor[DT, B, K])
    assert_type(x.where(m, 0), Tensor[DT, B, K])
    x.where(m, b)
""",
    ),
}

PROBE = """
def {slot}[D: {bound}, B, K](
    x: Tensor[D, B, K], b: Tensor[D, K], m: Tensor[bool_, B, K], i: Tensor[i64, B, K]
) -> None:
    assert_type(x {symbol} x, Tensor[D, B, K])
    assert_type(x {symbol} 1, Tensor[D, B, K])
    assert_type(1 {symbol} x, Tensor[D, B, K])
    assert_type(x {symbol} b, Tensor[D, B, K])
    assert_type(b {symbol} x, Tensor[D, B, K])
    assert_type(x {symbol} m, Tensor[D, B, K])
"""
INT_PROBE = """
    assert_type(m {symbol} 1.5, Tensor[f32, B, K])
    assert_type(1 {symbol} m, Tensor[{whole}, B, K])
    assert_type(i {symbol} 1, Tensor[{whole}, B, K])
"""

COMPARISON_PROBE = """
def {slot}[D: DType, B, K](x: Tensor[D, B, K], b: Tensor[D, K], m: Tensor[bool_, B, K]) -> None:
    assert_type(x {symbol} x, Tensor[bool_, B, K])
    assert_type(x {symbol} 1, Tensor[bool_, B, K])
    assert_type(x {symbol} m, Tensor[bool_, B, K])
    _ = x {symbol} b  # shape unknown to ty
"""

SIGN_PROBE = """
def {slot}[N: number, B](x: Tensor[N, B]) -> None:
    assert_type({symbol}x, Tensor[N, B])
"""

UNARY_PROBE = """
def {slot}[F: floating, B](x: Tensor[F, B]) -> None:
    assert_type(x.{slot}(), Tensor[F, B])
"""

REDUCTION_PROBE = """
def {slot}_{n}[{params}B, K](x: Tensor[{x}, B, K]) -> Tensor[{y}, B]:
    assert_type(x.{slot}(), Tensor[{y}])
    x.{slot}(-1, keep=True)
    return x.{slot}(K)
"""


def find_ops() -> dict[str, str]:
    """{"add": "Add"}: file name -> Op class. Files without a class are still stubs."""
    return {
        file.stem: node.name
        for file in sorted((CORE / "ops").glob("[!_]*.py"))
        for node in ast.parse(file.read_text()).body
        if isinstance(node, ast.ClassDef)
    }


def replace_region(text: str, region: str, body: str) -> str:
    pattern = rf"(# <gen_prims: {region}>\n).*?( *# </gen_prims: {region}>)"
    text, count = re.subn(pattern, lambda m: m[1] + body + m[2], text, flags=re.DOTALL)
    assert count == 1, f"{region}: {count} regions"

    return text


def operator(slot: str, name: str, symbol: str, bound: str, whole: str | None) -> str:
    names = {"slot": slot, "name": name, "symbol": symbol, "bound": bound}
    names["other"] = "number" if bound == "DType" else bound

    if whole is None:  # a single __rpow__, so no overloads
        numbers = ints = reflected = ""
        names |= {"all": bound, "me": ": Tensor[D, *S]"}
    else:
        numbers, ints = (INT_NUMBER, INT_INT) if whole == "f32" else (MASK_NUMBER, "")
        reflected = numbers.format(name=f"r{name}") + REFLECTED.format(**names).lstrip("\n")
        names |= {"all": "DType", "me": ""}

    parts = [numbers, OPERATOR, ints, BODY]
    forward = "".join(part.format(**names).lstrip("\n") for part in parts)

    return f"{forward}{reflected or '\n'}{REFLECTED_BODY.format(**names).lstrip('\n')}\n"


def comparison(slot: str, name: str, symbol: str) -> str:
    mismatch, ignore = "return NotImplemented", ""
    if name in EQUALITY:
        ignore = "  # ty: ignore[incompatible-method-override]"
        mismatch = f'raise TypeError(f"Tensor {symbol} {{type(other).__name__}}")'

    return COMPARISON.format(slot=slot, name=name, mismatch=mismatch, ignore=ignore)


def generate(ops: dict[str, str]) -> dict[Path, str]:
    slots = "".join(f"{slot} = Primitive()\n" for slot in ops)
    operators, methods, probes = "", "", ""

    for slot, op in ops.items():
        if op in INTERNAL:
            continue

        if op in REDUCTIONS:
            for n, (x, y) in enumerate(REDUCTIONS[op]):
                params = f"{x}, " if ":" in x else ""
                names = {"slot": slot, "params": params, "x": x.split(":")[0], "y": y, "n": n}
                overloads = REDUCTION.format(**names).replace("[]", "").replace(", ]", "]")

                methods += overloads.lstrip("\n") if n else overloads
                probes += REDUCTION_PROBE.format(**names)

            methods += REDUCTION_BODY.format(slot=slot).lstrip("\n")
        elif op in ELEMENTWISE:
            methods += UNARY.format(slot=slot)
            probes += UNARY_PROBE.format(slot=slot)
        elif op in METHODS:
            method, probe = METHODS[op]
            methods += method
            probes += probe
        elif op in COMPARISONS:
            name, symbol = COMPARISONS[op]
            operators += comparison(slot, name, symbol)
            probes += COMPARISON_PROBE.format(slot=slot, symbol=symbol)
        elif op in SIGNS:
            name, symbol = SIGNS[op]
            operators += SIGN.format(slot=slot, name=name)
            probes += SIGN_PROBE.format(slot=slot, symbol=symbol)
        else:
            name, symbol, bound, whole = OPERATORS[op]
            operators += operator(slot, name, symbol, bound, whole)
            probes += PROBE.format(slot=slot, symbol=symbol, bound=bound)
            if whole:
                probes += INT_PROBE.format(symbol=symbol, whole=whole).lstrip("\n")

    tensor = replace_region((CORE / "tensor.py").read_text(), "slots", slots)
    tensor = replace_region(tensor, "operators", operators.lstrip("\n") + "\n")

    imports = "".join(f"from axon._core.ops.{slot} import {op}\n" for slot, op in ops.items())
    binds = "".join(f"tensor.{slot}.op = {op}\n" for slot, op in ops.items())

    return {
        CORE / "tensor.py": replace_region(tensor, "methods", methods.lstrip("\n") + "\n"),
        CORE / "ops/__init__.py": f'"""Generated by scripts/gen_prims.py."""\n\n'
        f"from axon._core import tensor\n{imports}\n{binds}",
        PROBES: '"""Generated by scripts/gen_prims.py. Only ty reads this."""\n\n'
        "from typing import assert_type\n\n"
        "from axon._core.dtype import DType, f32, floating, i64, integer, number\n"
        "from axon._core.dtype import bool as bool_\n"
        f"from axon._core.tensor import Tensor\n{probes}",
    }


def ruff_format(code: str) -> str:
    return subprocess.run(
        ["ruff", "format", "-"], input=code, capture_output=True, text=True, check=True
    ).stdout


def main() -> None:
    files = {path: ruff_format(code) for path, code in generate(find_ops()).items()}
    stale = [path for path, code in files.items() if path.read_text() != code]

    if "--check" in sys.argv:
        if stale:
            sys.exit(f"Run scripts/gen_prims.py: {[path.name for path in stale]} out of date")
        return

    for path in stale:
        path.write_text(files[path])


if __name__ == "__main__":
    main()
