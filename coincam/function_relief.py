"""
Function-based heightmap reliefs (`SideReliefSetup.source_type == "function"`).

* Placement: design-normalized coords `x, y ∈ [-1, 1]`, `r ∈ [0, 1]` over the relief area, derived from
  coin-face millimetres through a 2×3 affine built from `scale_pct`, `aspect_ratio_x`, `rotate_deg`,
  `offset_x/y` exactly like image heightmaps (a square image spans the [-1, 1]² design cell).
* Evaluation: Rust `_coincam_rs.func_eval_grid` (Simple on CPU/rayon, WGSL/GLSL on GPU) when available;
  a vectorised numpy evaluator for Simple mode otherwise; and a client-rendered f32 raster
  (uploaded via `/api/function/upload-raster`) for WGSL/GLSL when the server has no GPU.
* Range mapping: auto-detects [0,1] / [-1,1] / fit over r ≤ 1 using a fixed-resolution probe, so preview
  and CAM grids map identically. NaN/Inf become the range minimum (counted).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import OverlayLayer, SideReliefSetup

try:  # pragma: no cover - availability depends on the build
    import _coincam_rs as _rs
except ImportError:  # pragma: no cover
    _rs = None


RANGE_TOL = 1e-6
PROBE_N = 513
RASTER_MIN_SIDE = 256
RASTER_DEFAULT_SIDE = 4096
RASTER_MAX_SIDE = 8192
_CHUNK_POINTS = 1 << 21

COORDS_FIELDS: List[str] = [
    "x",
    "y",
    "r",
    "theta",
    "x_mm",
    "y_mm",
    "r_mm",
    "R_mm",
    "tile_ix",
    "tile_iy",
    "z",
    "z_mm",
]
CONSTANTS: Dict[str, float] = {"pi": math.pi, "tau": 2.0 * math.pi, "e": math.e}

# name -> (min_args, max_args)
_FUNC_ARITY: Dict[str, Tuple[int, int]] = {
    **{n: (1, 1) for n in (
        "sin", "cos", "tan", "asin", "acos", "sinh", "cosh", "tanh", "sqrt", "abs", "sign",
        "floor", "ceil", "round", "fract", "exp", "log", "log2",
    )},
    "atan": (1, 2),
    "atan2": (2, 2),
    "mod": (2, 2),
    "min": (2, 16),
    "max": (2, 16),
    "clamp": (3, 3),
    "mix": (3, 3),
    "step": (2, 2),
    "smoothstep": (3, 3),
    "pow": (2, 2),
    "noise2": (2, 2),
    "fbm": (2, 3),
    "voronoi": (2, 2),
}
PRELUDE_NAMES: List[str] = sorted(_FUNC_ARITY.keys())


# ---------------------------------------------------------------------------
# Errors / diagnostics
# ---------------------------------------------------------------------------


class FunctionCodeError(ValueError):
    def __init__(self, message: str, line: int = 1, col: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.line = int(line)
        self.col = int(col)

    def as_dict(self) -> Dict[str, Any]:
        return {"line": self.line, "col": self.col, "message": self.message}


# ---------------------------------------------------------------------------
# Simple-mode tokenizer & Pratt parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>[ \t\r]+)
  | (?P<comment>//[^\n]*|\#[^\n]*)
  | (?P<nl>\n)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\*\*|<=|>=|==|!=|&&|\|\||[-+*/%^()?:,;=<>!])
    """,
    re.VERBOSE,
)

_BINARY_CONTINUATION = {"+", "-", "*", "/", "%", "^", "**", "<", "<=", ">", ">=", "==", "!=", "&&", "||", "?", ":", ",", "=", "("}


@dataclass
class _Tok:
    kind: str  # num | ident | op | sep | eof
    text: str
    line: int
    col: int


def _tokenize(code: str) -> List[_Tok]:
    toks: List[_Tok] = []
    pos = 0
    line = 1
    line_start = 0
    depth = 0
    n = len(code)
    while pos < n:
        m = _TOKEN_RE.match(code, pos)
        if m is None:
            raise FunctionCodeError(f"Unexpected character {code[pos]!r}", line, pos - line_start + 1)
        kind = m.lastgroup or ""
        text = m.group(0)
        col = pos - line_start + 1
        if kind == "nl":
            prev = toks[-1] if toks else None
            if depth == 0 and prev is not None and not (prev.kind == "op" and prev.text in _BINARY_CONTINUATION) and prev.kind != "sep":
                toks.append(_Tok("sep", "\n", line, col))
            line += 1
            line_start = m.end()
        elif kind == "op":
            if text == "(":
                depth += 1
            elif text == ")":
                depth = max(0, depth - 1)
            if text == ";":
                toks.append(_Tok("sep", ";", line, col))
            else:
                toks.append(_Tok("op", text, line, col))
        elif kind in ("num", "ident"):
            toks.append(_Tok(kind, text, line, col))
        pos = m.end()
    toks.append(_Tok("eof", "", line, pos - line_start + 1))
    return toks


# AST node tuples:
#   ("num", value) | ("var", name) | ("call", name, [args]) | ("bin", op, a, b) | ("un", op, a)
#   ("tern", cond, a, b)

_BIN_PREC = {
    "||": 1,
    "&&": 2,
    "==": 3, "!=": 3,
    "<": 4, "<=": 4, ">": 4, ">=": 4,
    "+": 5, "-": 5,
    "*": 6, "/": 6, "%": 6,
}
_POW_PREC = 8  # right-assoc, binds tighter than unary minus on its left operand (-x^2 == -(x^2))


@dataclass
class SimpleProgram:
    code: str
    statements: List[Tuple[str, Any]]  # ("let", name, expr) ; final ("ret", expr)
    result: Any
    locals: List[str] = field(default_factory=list)
    used_params: List[str] = field(default_factory=list)


class _Parser:
    def __init__(self, toks: List[_Tok]) -> None:
        self.toks = toks
        self.i = 0

    def peek(self, k: int = 0) -> _Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self) -> _Tok:
        t = self.toks[self.i]
        self.i = min(self.i + 1, len(self.toks) - 1)
        return t

    def expect(self, text: str) -> _Tok:
        t = self.peek()
        if t.kind != "op" or t.text != text:
            raise FunctionCodeError(f"Expected '{text}' but found {t.text or 'end of input'!r}", t.line, t.col)
        return self.next()

    def program(self) -> Tuple[List[Tuple[str, Any]], Any]:
        stmts: List[Tuple[str, Any]] = []
        result = None
        while True:
            while self.peek().kind == "sep":
                self.next()
            t = self.peek()
            if t.kind == "eof":
                break
            if result is not None:
                raise FunctionCodeError("Unreachable code after the result expression", t.line, t.col)
            if t.kind == "ident" and t.text in ("let", "var", "float", "const", "f32") and self.peek(1).kind == "ident":
                self.next()
                t = self.peek()
            if t.kind == "ident" and self.peek(1).kind == "op" and self.peek(1).text == "=":
                name_tok = self.next()
                self.next()
                if name_tok.text in CONSTANTS or name_tok.text in _FUNC_ARITY:
                    raise FunctionCodeError(f"Cannot assign to built-in '{name_tok.text}'", name_tok.line, name_tok.col)
                expr = self.expr(0)
                stmts.append(("let", name_tok.text, expr, name_tok))
            else:
                if t.kind == "ident" and t.text == "return":
                    self.next()
                result = self.expr(0)
            nt = self.peek()
            if nt.kind not in ("sep", "eof"):
                raise FunctionCodeError(f"Unexpected {nt.text!r}", nt.line, nt.col)
        if result is None:
            last = self.peek()
            if stmts:
                # Trailing assignment: use its value as the result
                result = ("var", stmts[-1][1], stmts[-1][3])
            else:
                raise FunctionCodeError("Empty expression", last.line, last.col)
        return stmts, result

    def expr(self, min_prec: int) -> Any:
        left = self.unary()
        while True:
            t = self.peek()
            if t.kind == "op" and t.text == "?" and min_prec == 0:
                self.next()
                a = self.expr(0)
                self.expect(":")
                b = self.expr(0)
                left = ("tern", left, a, b)
                continue
            if t.kind != "op" or t.text not in _BIN_PREC:
                break
            prec = _BIN_PREC[t.text]
            if prec <= min_prec - 1 or prec < min_prec:
                break
            self.next()
            right = self.expr(prec + 1)
            left = ("bin", t.text, left, right)
        return left

    def unary(self) -> Any:
        t = self.peek()
        if t.kind == "op" and t.text in ("-", "+", "!"):
            self.next()
            operand = self.unary()
            if t.text == "+":
                return operand
            return ("un", t.text, operand)
        return self.power()

    def power(self) -> Any:
        base = self.primary()
        t = self.peek()
        if t.kind == "op" and t.text in ("^", "**"):
            self.next()
            exp = self.unary()  # right-assoc; allows 2^-x
            return ("call", "pow", [base, exp], t)
        return base

    def primary(self) -> Any:
        t = self.next()
        if t.kind == "num":
            return ("num", float(t.text))
        if t.kind == "ident":
            if self.peek().kind == "op" and self.peek().text == "(":
                self.next()
                args: List[Any] = []
                if not (self.peek().kind == "op" and self.peek().text == ")"):
                    while True:
                        args.append(self.expr(0))
                        if self.peek().kind == "op" and self.peek().text == ",":
                            self.next()
                            continue
                        break
                self.expect(")")
                return ("call", t.text, args, t)
            if t.text in ("true", "false"):
                return ("num", 1.0 if t.text == "true" else 0.0)
            return ("var", t.text, t)
        if t.kind == "op" and t.text == "(":
            e = self.expr(0)
            self.expect(")")
            return e
        raise FunctionCodeError(f"Unexpected {t.text or 'end of input'!r}", t.line, t.col)


def parse_simple(code: str, param_names: Sequence[str] = ()) -> SimpleProgram:
    """Parse + semantically check a Simple-mode program; raises FunctionCodeError with line/col."""
    toks = _tokenize(code or "")
    stmts, result = _Parser(toks).program()
    known = set(COORDS_FIELDS) | set(CONSTANTS) | set(param_names)
    locals_: List[str] = []
    used_params: List[str] = []
    pset = set(param_names)

    def check(node: Any, scope: set) -> None:
        kind = node[0]
        if kind == "var":
            name = node[1]
            if name not in scope:
                tok = node[2]
                raise FunctionCodeError(f"Unknown variable '{name}'", tok.line, tok.col)
            if name in pset and name not in locals_ and name not in used_params:
                used_params.append(name)
        elif kind == "call":
            name, args, tok = node[1], node[2], node[3]
            if name not in _FUNC_ARITY:
                raise FunctionCodeError(f"Unknown function '{name}'", tok.line, tok.col)
            lo, hi = _FUNC_ARITY[name]
            if not (lo <= len(args) <= hi):
                want = str(lo) if lo == hi else f"{lo}–{hi}"
                raise FunctionCodeError(f"'{name}' expects {want} argument(s), got {len(args)}", tok.line, tok.col)
            for a in args:
                check(a, scope)
        elif kind == "bin":
            check(node[2], scope)
            check(node[3], scope)
        elif kind == "un":
            check(node[2], scope)
        elif kind == "tern":
            check(node[1], scope)
            check(node[2], scope)
            check(node[3], scope)

    scope = set(known)
    for st in stmts:
        check(st[2], scope)
        scope.add(st[1])
        if st[1] not in locals_:
            locals_.append(st[1])
    check(result, scope)
    return SimpleProgram(code=code, statements=stmts, result=result, locals=locals_, used_params=used_params)


# ---------------------------------------------------------------------------
# Numpy evaluation of Simple programs
# ---------------------------------------------------------------------------


def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic integer lattice hash -> float64 in [0, 1)."""
    with np.errstate(over="ignore"):
        h = (ix.astype(np.int64).astype(np.uint32) * np.uint32(374761393)) + (
            iy.astype(np.int64).astype(np.uint32) * np.uint32(668265263)
        ) + np.uint32((seed * 2654435761) & 0xFFFFFFFF)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return h.astype(np.float64) * (1.0 / 4294967296.0)


def _noise2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth value noise in [-1, 1]."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    fx = np.floor(x)
    fy = np.floor(y)
    tx = x - fx
    ty = y - fy
    ix = fx.astype(np.int64)
    iy = fy.astype(np.int64)
    ux = tx * tx * (3.0 - 2.0 * tx)
    uy = ty * ty * (3.0 - 2.0 * ty)
    a = _hash2(ix, iy)
    b = _hash2(ix + 1, iy)
    c = _hash2(ix, iy + 1)
    d = _hash2(ix + 1, iy + 1)
    v = a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
    return v * 2.0 - 1.0


def _fbm(x: np.ndarray, y: np.ndarray, octaves: Any = 5.0) -> np.ndarray:
    oct_arr = np.asarray(octaves, dtype=np.float64)
    n_oct = int(max(1, min(12, round(float(np.max(oct_arr)) if oct_arr.size else 5))))
    total = np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape, dtype=np.float64)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(n_oct):
        total = total + amp * _noise2(np.asarray(x) * freq, np.asarray(y) * freq)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / max(norm, 1e-12)


def _voronoi(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """F1 distance to the nearest jittered lattice feature point (≈ [0, 1])."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    fx = np.floor(x)
    fy = np.floor(y)
    ix = fx.astype(np.int64)
    iy = fy.astype(np.int64)
    best = np.full(np.broadcast(x, y).shape, np.inf, dtype=np.float64)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx = ix + ox
            cy = iy + oy
            px = cx + _hash2(cx, cy, 1)
            py = cy + _hash2(cx, cy, 2)
            d = np.hypot(px - x, py - y)
            best = np.minimum(best, d)
    return best


def _as_f(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=np.float64)


def _call_builtin(name: str, a: List[Any]) -> Any:
    if name == "sin":
        return np.sin(a[0])
    if name == "cos":
        return np.cos(a[0])
    if name == "tan":
        return np.tan(a[0])
    if name == "asin":
        return np.arcsin(a[0])
    if name == "acos":
        return np.arccos(a[0])
    if name == "atan":
        return np.arctan(a[0]) if len(a) == 1 else np.arctan2(a[0], a[1])
    if name == "atan2":
        return np.arctan2(a[0], a[1])
    if name == "sinh":
        return np.sinh(a[0])
    if name == "cosh":
        return np.cosh(a[0])
    if name == "tanh":
        return np.tanh(a[0])
    if name == "sqrt":
        return np.sqrt(a[0])
    if name == "abs":
        return np.abs(a[0])
    if name == "sign":
        return np.sign(a[0])
    if name == "floor":
        return np.floor(a[0])
    if name == "ceil":
        return np.ceil(a[0])
    if name == "round":
        return np.floor(_as_f(a[0]) + 0.5)
    if name == "fract":
        return _as_f(a[0]) - np.floor(a[0])
    if name == "mod":
        return _as_f(a[0]) - _as_f(a[1]) * np.floor(_as_f(a[0]) / _as_f(a[1]))
    if name == "min":
        out = a[0]
        for v in a[1:]:
            out = np.minimum(out, v)
        return out
    if name == "max":
        out = a[0]
        for v in a[1:]:
            out = np.maximum(out, v)
        return out
    if name == "clamp":
        return np.minimum(np.maximum(a[0], a[1]), a[2])
    if name == "mix":
        return _as_f(a[0]) + (_as_f(a[1]) - _as_f(a[0])) * _as_f(a[2])
    if name == "step":
        return np.where(_as_f(a[1]) < _as_f(a[0]), 0.0, 1.0)
    if name == "smoothstep":
        e0, e1, xv = _as_f(a[0]), _as_f(a[1]), _as_f(a[2])
        t = np.clip((xv - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    if name == "exp":
        return np.exp(a[0])
    if name == "log":
        return np.log(a[0])
    if name == "log2":
        return np.log2(a[0])
    if name == "pow":
        return np.power(_as_f(a[0]), _as_f(a[1]))
    if name == "noise2":
        return _noise2(a[0], a[1])
    if name == "fbm":
        return _fbm(a[0], a[1], a[2] if len(a) > 2 else 5.0)
    if name == "voronoi":
        return _voronoi(a[0], a[1])
    raise FunctionCodeError(f"Unknown function '{name}'")


def _eval_node(node: Any, env: Dict[str, Any]) -> Any:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        return env[node[1]]
    if kind == "call":
        return _call_builtin(node[1], [_eval_node(a, env) for a in node[2]])
    if kind == "un":
        v = _eval_node(node[2], env)
        if node[1] == "-":
            return -_as_f(v)
        return np.where(_as_f(v) != 0.0, 0.0, 1.0)
    if kind == "tern":
        c = _as_f(_eval_node(node[1], env))
        return np.where(c != 0.0, _eval_node(node[2], env), _eval_node(node[3], env))
    if kind == "bin":
        op = node[1]
        a = _as_f(_eval_node(node[2], env))
        b = _as_f(_eval_node(node[3], env))
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b
        if op == "%":
            return a - b * np.floor(a / b)
        if op == "<":
            return (a < b).astype(np.float64)
        if op == "<=":
            return (a <= b).astype(np.float64)
        if op == ">":
            return (a > b).astype(np.float64)
        if op == ">=":
            return (a >= b).astype(np.float64)
        if op == "==":
            return (a == b).astype(np.float64)
        if op == "!=":
            return (a != b).astype(np.float64)
        if op == "&&":
            return ((a != 0.0) & (b != 0.0)).astype(np.float64)
        if op == "||":
            return ((a != 0.0) | (b != 0.0)).astype(np.float64)
    raise FunctionCodeError(f"Bad expression node {kind}")


def eval_simple_program(prog: SimpleProgram, env: Dict[str, Any]) -> np.ndarray:
    local_env = dict(env)
    with np.errstate(all="ignore"):
        for st in prog.statements:
            local_env[st[1]] = _eval_node(st[2], local_env)
        out = _eval_node(prog.result, local_env)
    shape = np.shape(env["x"])
    return np.broadcast_to(_as_f(out), shape).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Simple -> WGSL / GLSL conversion (AST based) and Advanced -> Simple (single return only)
# ---------------------------------------------------------------------------


def _fmt_float(v: float) -> str:
    if not math.isfinite(v):
        return "0.0"
    s = repr(float(v))
    if "e" in s or "E" in s:
        mant, ex = s.lower().split("e")
        if "." not in mant:
            mant += ".0"
        return f"{mant}e{int(ex)}"
    if "." not in s:
        s += ".0"
    return s


def _shader_expr(node: Any, target: str, params: set, locals_: set) -> Tuple[str, str]:
    """Return (code, type) where type is 'f' (float) or 'b' (bool)."""
    wgsl = target == "wgsl"
    to_f = (lambda s: f"f32({s})") if wgsl else (lambda s: f"float({s})")

    def F(n: Any) -> str:
        s, t = _shader_expr(n, target, params, locals_)
        return to_f(s) if t == "b" else s

    def B(n: Any) -> str:
        s, t = _shader_expr(n, target, params, locals_)
        return s if t == "b" else f"({s} != 0.0)"

    kind = node[0]
    if kind == "num":
        return _fmt_float(node[1]), "f"
    if kind == "var":
        name = node[1]
        if name in locals_:
            return name, "f"
        if name in CONSTANTS:
            return _fmt_float(CONSTANTS[name]), "f"
        if name in params:
            return f"P.{name}", "f"
        return f"c.{name}", "f"
    if kind == "call":
        name, args = node[1], node[2]
        fa = [F(a) for a in args]
        if name in ("min", "max") and len(fa) > 2:
            acc = fa[0]
            for v in fa[1:]:
                acc = f"{name}({acc}, {v})"
            return acc, "f"
        if name == "mod":
            if wgsl:
                return f"mod_floor({fa[0]}, {fa[1]})", "f"
            return f"mod({fa[0]}, {fa[1]})", "f"
        if name == "atan2" or (name == "atan" and len(fa) == 2):
            return (f"atan2({fa[0]}, {fa[1]})" if wgsl else f"atan({fa[0]}, {fa[1]})"), "f"
        if name == "round":
            return f"floor({fa[0]} + 0.5)", "f"
        if name == "fbm" and len(fa) == 2:
            fa.append("5.0")
        return f"{name}({', '.join(fa)})", "f"
    if kind == "un":
        if node[1] == "-":
            return f"(-{F(node[2])})", "f"
        return f"(!{B(node[2])})", "b"
    if kind == "tern":
        c = B(node[1])
        a = F(node[2])
        b = F(node[3])
        if wgsl:
            return f"select({b}, {a}, {c})", "f"
        return f"({c} ? {a} : {b})", "f"
    if kind == "bin":
        op = node[1]
        if op in ("&&", "||"):
            return f"({B(node[2])} {op} {B(node[3])})", "b"
        if op in ("<", "<=", ">", ">=", "==", "!="):
            return f"({F(node[2])} {op} {F(node[3])})", "b"
        if op == "%":
            a, b = F(node[2]), F(node[3])
            return (f"mod_floor({a}, {b})" if wgsl else f"mod({a}, {b})"), "f"
        return f"({F(node[2])} {op} {F(node[3])})", "f"
    raise FunctionCodeError(f"Cannot convert node {kind}")


def _strip_outer_parens(s: str) -> str:
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    ok = False
                    break
        if not ok:
            break
        s = s[1:-1]
    return s


def simple_to_shader(code: str, target: str, param_names: Sequence[str]) -> str:
    prog = parse_simple(code, param_names)
    params = set(param_names)
    locals_: set = set()
    lines: List[str] = []
    assign_counts: Dict[str, int] = {}
    for st in prog.statements:
        assign_counts[st[1]] = assign_counts.get(st[1], 0) + 1
    for st in prog.statements:
        rhs, _t = _shader_expr(st[2], target, params, locals_)
        rhs = _strip_outer_parens(rhs)
        if st[1] in locals_:
            lines.append(f"    {st[1]} = {rhs};")
        elif target == "wgsl":
            kw = "var" if assign_counts[st[1]] > 1 else "let"
            lines.append(f"    {kw} {st[1]} = {rhs};")
        else:
            lines.append(f"    float {st[1]} = {rhs};")
        locals_.add(st[1])
    ret, t = _shader_expr(prog.result, target, params, locals_)
    if t == "b":
        ret = f"f32({ret})" if target == "wgsl" else f"float({ret})"
    ret = _strip_outer_parens(ret)
    body = "\n".join(lines + [f"    return {ret};"])
    if target == "wgsl":
        return f"fn height(c: Coords) -> f32 {{\n{body}\n}}\n"
    return f"float height(Coords c) {{\n{body}\n}}\n"


_ADV_RE = {
    "wgsl": re.compile(r"^\s*fn\s+height\s*\(\s*c\s*:\s*Coords\s*\)\s*->\s*f32\s*\{\s*return\s+(?P<expr>.*?);\s*\}\s*$", re.S),
    "glsl": re.compile(r"^\s*float\s+height\s*\(\s*Coords\s+c\s*\)\s*\{\s*return\s+(?P<expr>.*?);\s*\}\s*$", re.S),
}


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def shader_to_simple(code: str, source: str, param_names: Sequence[str]) -> str:
    rx = _ADV_RE.get(source)
    if rx is None:
        raise FunctionCodeError(f"Unknown source mode '{source}'")
    m = rx.match(_strip_comments(code))
    if m is None:
        raise FunctionCodeError(
            "Only a single `height` function whose body is exactly `return <expr>;` (no helper "
            "functions, locals or extra statements) can be converted to Simple."
        )
    expr = m.group("expr").strip()
    if re.search(r"\bselect\s*\(|\bvec[234]|\bif\b|\bfor\b|;", expr):
        raise FunctionCodeError("The returned expression uses shader-only constructs (select/vectors/statements).")
    expr = re.sub(r"\bc\.([A-Za-z_]\w*)", r"\1", expr)
    expr = re.sub(r"\bP\.([A-Za-z_]\w*)", r"\1", expr)
    expr = re.sub(r"\bmod_floor\s*\(", "mod(", expr)
    expr = re.sub(r"\b(?:f32|float)\s*\(", "(", expr)
    expr = re.sub(r"(\d+\.\d*|\d+)[fu]\b", r"\1", expr)
    parse_simple(expr, param_names)  # validate
    return expr


# ---------------------------------------------------------------------------
# Rust backend shims
# ---------------------------------------------------------------------------


def rust_has(name: str) -> bool:
    return _rs is not None and hasattr(_rs, name)


def _rust_supports_base_z() -> bool:
    if not rust_has("func_eval_grid"):
        return False
    sig = getattr(_rs.func_eval_grid, "__text_signature__", None) or ""
    return "base_z" in sig


def gpu_available() -> bool:
    if not rust_has("func_gpu_available"):
        return False
    try:
        return bool(_rs.func_gpu_available())
    except Exception:
        return False


def prelude_entries(mode: str = "simple") -> List[Dict[str, Any]]:
    """Autocomplete entries [{name, kind: func|var|const, sig, doc}] (Rust-provided when available)."""
    if rust_has("func_prelude_names"):
        try:
            items = list(_rs.func_prelude_names(mode))
            out: List[Dict[str, Any]] = []
            for it in items:
                if isinstance(it, dict):
                    out.append({
                        "name": str(it.get("name", "")),
                        "kind": str(it.get("kind", "func")),
                        "sig": str(it.get("sig", "") or ""),
                        "doc": str(it.get("doc", "") or ""),
                    })
                else:
                    out.append({"name": str(it), "kind": "func", "sig": "", "doc": ""})
            if out:
                existing = {e["name"] for e in out}
                if "z" not in existing:
                    out.append({"name": "z", "kind": "var", "sig": "f32", "doc": "Base relief normalized height [0, 1] (overlays)"})
                if "z_mm" not in existing:
                    out.append({"name": "z_mm", "kind": "var", "sig": "f32", "doc": "Base relief height in mm (z * relief_depth)"})
                return out
        except Exception:
            pass
    consts = CONSTANTS.keys() if mode == "simple" else [k.upper() for k in CONSTANTS]
    return (
        [{"name": n, "kind": "func", "sig": "", "doc": ""} for n in PRELUDE_NAMES]
        + [{"name": n, "kind": "const", "sig": "", "doc": ""} for n in consts]
        + [{"name": n, "kind": "var", "sig": "", "doc": ""} for n in COORDS_FIELDS]
    )


def prelude_names(mode: str = "simple") -> List[str]:
    return [e["name"] for e in prelude_entries(mode) if e["name"]]


def params_dict(params: Sequence[Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for p in params or []:
        if isinstance(p, dict):
            name, value = p.get("name"), p.get("value", 0.0)
        else:
            name, value = getattr(p, "name", None), getattr(p, "value", 0.0)
        if name:
            out[str(name)] = float(value)
    return out


def check_code(mode: str, code: str, params: Sequence[Any]) -> Dict[str, Any]:
    names = list(params_dict(params).keys())
    if rust_has("func_check") and (mode != "simple" or _rust_supports_base_z()):
        try:
            res = _normalize_check_result(_rs.func_check(mode, code, names))
            if mode == "simple" and res["ok"] and "^" in _strip_comments(code):
                if not any("pow" in w.lower() for w in res["warnings"]):
                    res["warnings"].append("`^` is power in Simple mode; it becomes pow() when converted to WGSL/GLSL.")
            return res
        except Exception as exc:  # fall back to Python checks for Simple
            if mode != "simple":
                return {"ok": False, "errors": [{"line": 1, "col": 1, "message": str(exc)}], "warnings": []}
    if mode == "simple":
        try:
            prog = parse_simple(code, names)
        except FunctionCodeError as exc:
            return {"ok": False, "errors": [exc.as_dict()], "warnings": []}
        warnings = []
        if "^" in _strip_comments(code):
            warnings.append("`^` is power in Simple mode; it becomes pow() when converted to WGSL/GLSL.")
        unused = [n for n in names if n not in prog.used_params]
        if unused:
            warnings.append("Unused parameter(s): " + ", ".join(unused))
        return {"ok": True, "errors": [], "warnings": warnings}
    return {
        "ok": True,
        "errors": [],
        "warnings": ["Shader validation requires the Rust backend; code will be validated when rendered."],
    }


def _normalize_check_result(res: Any) -> Dict[str, Any]:
    if isinstance(res, dict):
        errs = res.get("errors") or []
        out_errs = []
        for e in errs:
            if isinstance(e, dict):
                out_errs.append({
                    "line": int(e.get("line", 1) if e.get("line") is not None else 1),
                    "col": int(e.get("col", e.get("column", 1)) or 1),
                    "message": str(e.get("message", e.get("msg", ""))),
                })
            else:
                out_errs.append({"line": 1, "col": 1, "message": str(e)})
        return {"ok": bool(res.get("ok", not out_errs)) and not out_errs, "errors": out_errs, "warnings": [str(w) for w in res.get("warnings") or []]}
    if res is None or res is True:
        return {"ok": True, "errors": [], "warnings": []}
    return {"ok": False, "errors": [{"line": 1, "col": 1, "message": str(res)}], "warnings": []}


def convert_code(from_mode: str, to_mode: str, code: str, params: Sequence[Any]) -> Dict[str, Any]:
    names = list(params_dict(params).keys())
    if from_mode == to_mode:
        return {"ok": True, "code": code, "warnings": [], "error": None}
    if rust_has("func_convert"):
        try:
            res = _rs.func_convert(code, from_mode, to_mode, names)
            if isinstance(res, dict):
                return {
                    "ok": bool(res.get("ok", True)) and not res.get("error"),
                    "code": str(res.get("code", "") or ""),
                    "warnings": [str(w) for w in res.get("warnings") or []],
                    "error": res.get("error") or None,
                }
            if isinstance(res, (tuple, list)) and len(res) >= 1:
                return {"ok": True, "code": str(res[0]), "warnings": [str(w) for w in (res[1] if len(res) > 1 else [])], "error": None}
            return {"ok": True, "code": str(res), "warnings": [], "error": None}
        except Exception as exc:
            if not (from_mode == "simple" or to_mode == "simple"):
                return {"ok": False, "code": "", "warnings": [], "error": str(exc)}
    try:
        if from_mode == "simple" and to_mode in ("wgsl", "glsl"):
            warnings = []
            if "^" in _strip_comments(code) or "**" in code:
                warnings.append("`^`/`**` converted to pow().")
            return {"ok": True, "code": simple_to_shader(code, to_mode, names), "warnings": warnings, "error": None}
        if to_mode == "simple" and from_mode in ("wgsl", "glsl"):
            return {"ok": True, "code": shader_to_simple(code, from_mode, names), "warnings": [], "error": None}
    except FunctionCodeError as exc:
        return {"ok": False, "code": "", "warnings": [], "error": exc.message}
    return {
        "ok": False,
        "code": "",
        "warnings": [],
        "error": "WGSL ↔ GLSL conversion requires the Rust (naga) backend.",
    }


# ---------------------------------------------------------------------------
# Placement affine & coordinate generation
# ---------------------------------------------------------------------------


def relief_radius_mm(base_diam: float, setup: SideReliefSetup) -> float:
    return max(1e-4, 0.5 * float(base_diam) * max(float(setup.scale_pct) / 100.0, 1e-4))


def placement_affine(setup: SideReliefSetup, R_mm: float) -> Tuple[float, float, float, float, float, float]:
    """2×3 affine (a,b,c,d,e,f): x = a*X + b*Y + c, y = d*X + e*Y + f (coin mm → design-normalized)."""
    ang = math.radians(float(setup.rotate_deg))
    ca, sa = math.cos(ang), math.sin(ang)
    sx = 1.0 / (R_mm * float(setup.aspect_ratio_x))
    sy = 1.0 / R_mm
    ox, oy = float(setup.offset_x), float(setup.offset_y)
    # lx = (X-ox)*ca + (Y-oy)*sa ; ly = -(X-ox)*sa + (Y-oy)*ca
    a, b = ca * sx, sa * sx
    d, e = -sa * sy, ca * sy
    c = -(a * ox + b * oy)
    f = -(d * ox + e * oy)
    return (a, b, c, d, e, f)


def _invert_affine(A: Sequence[float]) -> Tuple[float, float, float, float, float, float]:
    a, b, c, d, e, f = A
    det = a * e - b * d
    if abs(det) < 1e-18:
        raise ValueError("Degenerate placement affine")
    ia, ib = e / det, -b / det
    id_, ie = -d / det, a / det
    ic = -(ia * c + ib * f)
    if_ = -(id_ * c + ie * f)
    return (ia, ib, ic, id_, ie, if_)


def build_coords_env(
    X: np.ndarray,
    Y: np.ndarray,
    affine: Sequence[float],
    R_mm: float,
    tile_input: bool,
    tile_mirror: bool,
    params: Dict[str, float],
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> Dict[str, Any]:
    a, b, c, d, e, f = affine
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    x = a * X + b * Y + c
    y = d * X + e * Y + f
    if tile_input:
        tx = np.floor((x + 1.0) * 0.5)
        ty = np.floor((y + 1.0) * 0.5)
        fx = (x + 1.0) - 2.0 * tx
        fy = (y + 1.0) - 2.0 * ty
        if tile_mirror:
            fx = np.where(np.mod(tx, 2.0) != 0.0, 2.0 - fx, fx)
            fy = np.where(np.mod(ty, 2.0) != 0.0, 2.0 - fy, fy)
        x = fx - 1.0
        y = fy - 1.0
    else:
        tx = np.zeros_like(x)
        ty = np.zeros_like(y)
    if base_z is not None:
        z_arr = np.broadcast_to(np.asarray(base_z, dtype=np.float64), x.shape)
        z_mm_arr = z_arr * float(relief_depth_mm)
    else:
        z_arr = np.zeros_like(x)
        z_mm_arr = np.zeros_like(x)
    env: Dict[str, Any] = dict(params)
    env.update({
        "x": x,
        "y": y,
        "r": np.hypot(x, y),
        "theta": np.arctan2(y, x),
        "x_mm": X,
        "y_mm": Y,
        "r_mm": np.hypot(X, Y),
        "R_mm": float(R_mm),
        "tile_ix": tx,
        "tile_iy": ty,
        "z": z_arr,
        "z_mm": z_mm_arr,
    })
    env.update(CONSTANTS)
    return env


# ---------------------------------------------------------------------------
# Client raster store (WebGPU fallback)
# ---------------------------------------------------------------------------

_RASTER_LOCK = threading.Lock()
_RASTERS: "OrderedDict[str, np.ndarray]" = OrderedDict()
_RASTER_MAX_ENTRIES = 8


def raster_key(mode: str, code: str, params: Sequence[Any]) -> str:
    payload = {"mode": str(mode), "code": str(code or ""), "params": params_dict(params)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def setup_raster_key(setup: SideReliefSetup) -> str:
    return raster_key(setup.func_mode, setup.func_code, setup.func_params)


def store_raster(key: str, arr: np.ndarray) -> None:
    with _RASTER_LOCK:
        _RASTERS[key] = arr
        _RASTERS.move_to_end(key)
        while len(_RASTERS) > _RASTER_MAX_ENTRIES:
            _RASTERS.popitem(last=False)


def get_raster(key: str) -> Optional[np.ndarray]:
    with _RASTER_LOCK:
        arr = _RASTERS.get(key)
        if arr is not None:
            _RASTERS.move_to_end(key)
        return arr


def clear_rasters() -> None:
    with _RASTER_LOCK:
        _RASTERS.clear()


def uses_client_raster(setup: SideReliefSetup) -> bool:
    return setup.func_mode != "simple" and not (gpu_available() and rust_has("func_eval_grid"))


def needs_client_raster(setup: SideReliefSetup) -> bool:
    return uses_client_raster(setup) and get_raster(setup_raster_key(setup)) is None


def _sample_raster(raster: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear sample a [-1,1]² raster (row 0 = y=-1, pixel centres) → NaN-free outside → -inf marker."""
    n_y, n_x = raster.shape
    u = (np.asarray(x) + 1.0) * 0.5 * n_x - 0.5
    v = (np.asarray(y) + 1.0) * 0.5 * n_y - 0.5
    inside = (np.asarray(x) >= -1.0) & (np.asarray(x) <= 1.0) & (np.asarray(y) >= -1.0) & (np.asarray(y) <= 1.0)
    u = np.clip(u, 0.0, n_x - 1.0)
    v = np.clip(v, 0.0, n_y - 1.0)
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    u1 = np.minimum(u0 + 1, n_x - 1)
    v1 = np.minimum(v0 + 1, n_y - 1)
    du = u - u0
    dv = v - v0
    r = raster
    val = (1.0 - dv) * ((1.0 - du) * r[v0, u0] + du * r[v0, u1]) + dv * ((1.0 - du) * r[v1, u0] + du * r[v1, u1])
    return np.where(inside, val, -np.inf)


# ---------------------------------------------------------------------------
# Raw grid evaluation (dispatch)
# ---------------------------------------------------------------------------


@dataclass
class FunctionEvalContext:
    setup: SideReliefSetup
    affine: Tuple[float, float, float, float, float, float]
    R_mm: float
    params: Dict[str, float]
    backend: str  # "rust" | "python" | "raster" | "missing_raster"
    program: Optional[SimpleProgram] = None
    raster: Optional[np.ndarray] = None
    errors: List[Dict[str, Any]] = field(default_factory=list)


def make_context(setup: SideReliefSetup, base_diam: float) -> FunctionEvalContext:
    R_mm = relief_radius_mm(base_diam, setup)
    A = placement_affine(setup, R_mm)
    params = params_dict(setup.func_params)
    ctx = FunctionEvalContext(setup=setup, affine=A, R_mm=R_mm, params=params, backend="python")
    if setup.func_mode == "simple":
        if rust_has("func_eval_grid"):
            ctx.backend = "rust"
        else:
            try:
                ctx.program = parse_simple(setup.func_code, list(params.keys()))
            except FunctionCodeError as exc:
                ctx.errors.append(exc.as_dict())
    elif gpu_available() and rust_has("func_eval_grid"):
        ctx.backend = "rust"
    else:
        ras = get_raster(setup_raster_key(setup))
        if ras is None:
            ctx.backend = "missing_raster"
        else:
            ctx.backend = "raster"
            ctx.raster = ras
    return ctx


_RUST_ERR_RE = re.compile(r"at\s+(\d+):(\d+):\s*(.*)$", re.S)


def _rust_error_dict(exc: BaseException) -> Dict[str, Any]:
    msg = str(exc)
    m = _RUST_ERR_RE.search(msg)
    if m:
        return {"line": int(m.group(1)), "col": int(m.group(2)), "message": m.group(3).strip()}
    return {"line": 1, "col": 1, "message": msg}


def _rust_eval_grid(
    ctx: FunctionEvalContext,
    nx: int,
    ny: int,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> np.ndarray:
    s = ctx.setup
    names = list(ctx.params.keys())
    args = (
        s.func_mode,
        s.func_code,
        names,
        [float(ctx.params[n]) for n in names],
        int(nx),
        int(ny),
        float(x0),
        float(y0),
        float(dx),
        float(dy),
        [float(v) for v in ctx.affine],
        float(ctx.R_mm),
        bool(s.tile_input),
        bool(s.tile_mirror),
        int(s.func_supersample),
    )
    if _rust_supports_base_z():
        bz_arg = np.ascontiguousarray(base_z, dtype=np.float32) if base_z is not None else None
        try:
            res = _rs.func_eval_grid(*args, base_z=bz_arg, relief_depth_mm=float(relief_depth_mm))
        except TypeError:
            if bz_arg is not None and bz_arg.ndim != 1:
                res = _rs.func_eval_grid(
                    *args,
                    base_z=np.ascontiguousarray(bz_arg.ravel(), dtype=np.float32),
                    relief_depth_mm=float(relief_depth_mm),
                )
            else:
                raise
    else:
        res = _rs.func_eval_grid(*args)
    arr = res[0] if isinstance(res, (tuple, list)) else res
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(ny, nx)
    return arr


def _rust_eval_guarded(
    ctx: FunctionEvalContext,
    nx: int,
    ny: int,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> Optional[np.ndarray]:
    """Call Rust; on compile errors record them, on 'no GPU' switch to the client-raster path."""
    try:
        return _rust_eval_grid(ctx, nx, ny, x0, y0, dx, dy, base_z=base_z, relief_depth_mm=relief_depth_mm)
    except ValueError as exc:
        ctx.errors.append(_rust_error_dict(exc))
        return None
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "cancel" in msg:
            raise
        if ctx.setup.func_mode != "simple" and "gpu" in msg:
            ras = get_raster(setup_raster_key(ctx.setup))
            ctx.backend = "raster" if ras is not None else "missing_raster"
            ctx.raster = ras
            return None
        ctx.errors.append({"line": 1, "col": 1, "message": str(exc)})
        return None


def _eval_points(
    ctx: FunctionEvalContext,
    X: np.ndarray,
    Y: np.ndarray,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> np.ndarray:
    s = ctx.setup
    env = build_coords_env(
        X,
        Y,
        ctx.affine,
        ctx.R_mm,
        bool(s.tile_input),
        bool(s.tile_mirror),
        ctx.params,
        base_z=base_z,
        relief_depth_mm=relief_depth_mm,
    )
    if ctx.backend == "raster" and ctx.raster is not None:
        return _sample_raster(ctx.raster, env["x"], env["y"])
    if ctx.program is None:
        return np.zeros(np.shape(X), dtype=np.float64)
    return eval_simple_program(ctx.program, env)


def eval_raw_grid(
    ctx: FunctionEvalContext,
    xs: np.ndarray,
    ys: np.ndarray,
    mask: Optional[np.ndarray] = None,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> np.ndarray:
    """Evaluate raw function values (float32, NaN allowed; -inf = outside client raster) at grid nodes."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    nx, ny = len(xs), len(ys)
    dx = float(xs[1] - xs[0]) if nx > 1 else 1.0
    dy = float(ys[1] - ys[0]) if ny > 1 else 1.0
    if ctx.backend == "missing_raster" or ctx.errors:
        return np.zeros((ny, nx), dtype=np.float32)
    if ctx.backend == "rust":
        if base_z is not None and not _rust_supports_base_z() and ctx.setup.func_mode == "simple":
            # Fallback to Python Simple evaluator when Rust extension lacks base_z support
            if ctx.program is None:
                try:
                    ctx.program = parse_simple(ctx.setup.func_code, list(ctx.params.keys()))
                except FunctionCodeError as exc:
                    ctx.errors.append(exc.as_dict())
                    return np.zeros((ny, nx), dtype=np.float32)
        else:
            arr = _rust_eval_guarded(
                ctx, nx, ny, float(xs[0]), float(ys[0]), dx, dy, base_z=base_z, relief_depth_mm=relief_depth_mm
            )
            if arr is not None:
                return arr
            if ctx.backend != "raster":
                return np.zeros((ny, nx), dtype=np.float32)

    ss = int(ctx.setup.func_supersample) if ctx.backend != "raster" else 1
    offs = [((k + 0.5) / ss - 0.5) for k in range(ss)]
    out = np.zeros((ny, nx), dtype=np.float32)
    rows_per_chunk = max(1, _CHUNK_POINTS // max(1, nx * ss * ss))
    bz_arr = np.asarray(base_z, dtype=np.float64) if base_z is not None else None
    for r0 in range(0, ny, rows_per_chunk):
        r1 = min(ny, r0 + rows_per_chunk)
        Yc = np.broadcast_to(ys[r0:r1, None], (r1 - r0, nx))
        Xc = np.broadcast_to(xs[None, :], (r1 - r0, nx))
        if mask is not None:
            m = mask[r0:r1]
            if not np.any(m):
                continue
            Xp, Yp = Xc[m], Yc[m]
            bz_p = bz_arr[r0:r1][m] if bz_arr is not None else None
        else:
            Xp, Yp = Xc.ravel(), Yc.ravel()
            bz_p = bz_arr[r0:r1].ravel() if bz_arr is not None else None
        acc = np.zeros(Xp.shape, dtype=np.float64)
        for oy in offs:
            for ox in offs:
                acc += _eval_points(
                    ctx, Xp + ox * dx, Yp + oy * dy, base_z=bz_p, relief_depth_mm=relief_depth_mm
                )
        acc /= float(ss * ss)
        if mask is not None:
            blk = out[r0:r1]
            blk[m] = acc.astype(np.float32)
        else:
            out[r0:r1] = acc.reshape(r1 - r0, nx).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Range detection & mapping
# ---------------------------------------------------------------------------


@dataclass
class RangeInfo:
    detected: str  # auto-classified range: unit | signed | fit
    lo: float
    hi: float
    actual_min: float
    actual_max: float
    nan_count: int
    mode: str = "unit"  # applied mode: unit | signed | fit | custom


def classify_range(vmin: float, vmax: float) -> Tuple[str, float, float]:
    if not (math.isfinite(vmin) and math.isfinite(vmax)):
        return "unit", 0.0, 1.0
    if vmin >= -RANGE_TOL and vmax <= 1.0 + RANGE_TOL:
        return "unit", 0.0, 1.0
    if vmin >= -1.0 - RANGE_TOL and vmax <= 1.0 + RANGE_TOL:
        return "signed", -1.0, 1.0
    return "fit", float(vmin), float(vmax)


def _stats(raw: np.ndarray, sel: np.ndarray) -> Tuple[float, float, int]:
    vals = raw[sel]
    neg_inf_outside = np.isneginf(vals)  # outside client raster: not a NaN
    vals = vals[~neg_inf_outside]
    finite = np.isfinite(vals)
    nan_count = int(vals.size - int(finite.sum()))
    if not np.any(finite):
        return float("nan"), float("nan"), nan_count
    fv = vals[finite]
    return float(fv.min()), float(fv.max()), nan_count


_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE: "OrderedDict[str, Tuple[float, float, int]]" = OrderedDict()


def _probe_key(ctx: FunctionEvalContext) -> str:
    s = ctx.setup
    payload = {
        "mode": s.func_mode,
        "code": s.func_code,
        "params": ctx.params,
        "affine": [round(v, 12) for v in ctx.affine],
        "R": round(ctx.R_mm, 9),
        "backend": ctx.backend,
        "raster": setup_raster_key(s) if ctx.backend == "raster" else "",
        "tile_input": bool(s.tile_input),
        "tile_mirror": bool(s.tile_mirror),
        "ss": int(s.func_supersample),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def probe_stats(ctx: FunctionEvalContext, n: int = PROBE_N) -> Tuple[float, float, int]:
    """Min/max/nan_count of raw values over the design disk r ≤ 1 at a fixed resolution."""
    key = _probe_key(ctx)
    with _PROBE_CACHE_LOCK:
        hit = _PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    # Bounding box of the design unit disk (ellipse) in coin mm
    ia, ib, ic, id_, ie, if_ = _invert_affine(ctx.affine)
    hx = math.hypot(ia, ib)
    hy = math.hypot(id_, ie)
    xs = np.linspace(ic - hx, ic + hx, n)
    ys = np.linspace(if_ - hy, if_ + hy, n)
    a, b, c, d, e, f = ctx.affine
    XX, YY = np.meshgrid(xs, ys)
    xd = a * XX + b * YY + c
    yd = d * XX + e * YY + f
    disk = (xd * xd + yd * yd) <= 1.0 + 1e-9
    backend_before = ctx.backend
    raw = eval_raw_grid(ctx, xs, ys, mask=None if ctx.backend == "rust" else disk)
    stats = _stats(raw, disk)
    if ctx.errors or ctx.backend != backend_before:
        return stats
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE[key] = stats
        while len(_PROBE_CACHE) > 64:
            _PROBE_CACHE.popitem(last=False)
    return stats


def _resolve_range_from_stats(
    s: SideReliefSetup, vmin: float, vmax: float, nan_count: int
) -> RangeInfo:
    detected, auto_lo, auto_hi = classify_range(vmin, vmax)
    req_mode = s.func_range_mode
    if req_mode == "auto":
        applied, lo, hi = detected, auto_lo, auto_hi
    elif req_mode == "unit":
        applied, lo, hi = "unit", 0.0, 1.0
    elif req_mode == "signed":
        applied, lo, hi = "signed", -1.0, 1.0
    elif req_mode == "fit":
        applied = "fit"
        lo, hi = (vmin, vmax) if math.isfinite(vmin) and math.isfinite(vmax) else (0.0, 1.0)
    else:
        applied, lo, hi = "custom", float(s.func_range_min), float(s.func_range_max)
    return RangeInfo(detected, float(lo), float(hi), vmin, vmax, nan_count, mode=applied)


def resolve_range(ctx: FunctionEvalContext) -> RangeInfo:
    s = ctx.setup
    if ctx.backend == "missing_raster" or ctx.errors:
        return RangeInfo("unit", 0.0, 1.0, float("nan"), float("nan"), 0, mode="unit")
    vmin, vmax, nan_count = probe_stats(ctx)
    return _resolve_range_from_stats(s, vmin, vmax, nan_count)


def map_raw_to_norm(raw: np.ndarray, lo: float, hi: float) -> Tuple[np.ndarray, int]:
    """Map raw values to [0, 1] (clamped). NaN/±Inf → 0 (range min); returns (norm, nan_count)."""
    span = float(hi) - float(lo)
    finite = np.isfinite(raw)
    nan_count = int(raw.size - int(finite.sum()) - int(np.isneginf(raw).sum()))
    if abs(span) < 1e-12:
        norm = np.zeros(raw.shape, dtype=np.float32)
    else:
        with np.errstate(all="ignore"):
            norm = ((raw - np.float32(lo)) * np.float32(1.0 / span)).astype(np.float32)
        np.clip(norm, 0.0, 1.0, out=norm)
    norm[~finite] = 0.0
    return norm, nan_count


@dataclass
class FunctionReliefResult:
    norm: np.ndarray
    range_info: RangeInfo
    nan_count: int
    backend: str
    errors: List[Dict[str, Any]]
    raster_key: str
    needs_client_raster: bool


def function_relief_on_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    cut_mask: np.ndarray,
    base_diam: float,
    setup: SideReliefSetup,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> FunctionReliefResult:
    ctx = make_context(setup, base_diam)
    rkey = setup_raster_key(setup)
    if base_z is not None:
        raw = eval_raw_grid(
            ctx,
            xs,
            ys,
            mask=None if ctx.backend == "rust" else cut_mask,
            base_z=base_z,
            relief_depth_mm=relief_depth_mm,
        )
        if ctx.backend == "missing_raster" or ctx.errors:
            rinfo = RangeInfo("unit", 0.0, 1.0, float("nan"), float("nan"), 0, mode="unit")
        else:
            sel = cut_mask if cut_mask is not None else np.ones(raw.shape, dtype=bool)
            vmin, vmax, stat_nan = _stats(raw, sel)
            rinfo = _resolve_range_from_stats(setup, vmin, vmax, stat_nan)
    else:
        rinfo = resolve_range(ctx)
        raw = eval_raw_grid(ctx, xs, ys, mask=None if ctx.backend == "rust" else cut_mask)
    norm, nan_count = map_raw_to_norm(raw, rinfo.lo, rinfo.hi)
    floor_pct = float(setup.z_floor_pct)
    if floor_pct > 1e-6:
        f = floor_pct / 100.0
        norm = np.clip((norm - np.float32(f)) / np.float32(max(1.0 - f, 1e-6)), 0.0, 1.0).astype(np.float32)
    norm[~cut_mask] = 0.0
    if cut_mask is not None:
        nan_count = int((~np.isfinite(raw[cut_mask]) & ~np.isneginf(raw[cut_mask])).sum())
    return FunctionReliefResult(
        norm=norm,
        range_info=rinfo,
        nan_count=nan_count,
        backend=ctx.backend,
        errors=list(ctx.errors),
        raster_key=rkey,
        needs_client_raster=ctx.backend == "missing_raster",
    )


# ---------------------------------------------------------------------------
# Phase 2: Function Overlay
# ---------------------------------------------------------------------------


def effective_overlay_mask_mode(setup: SideReliefSetup) -> str:
    if setup.func_overlay_mask_mode == "all" and setup.func_overlay_field_only:
        return "field_only"
    return setup.func_overlay_mask_mode


def overlay_layer_proxy_setup(side_setup: SideReliefSetup, layer: OverlayLayer) -> SideReliefSetup:
    """
    Build a `SideReliefSetup` proxy representing a single `OverlayLayer` so it can reuse
    the exact same evaluation, range-detection, and client-raster pipeline as primary function reliefs.
    Applies `scale_pct`, `offset_x`, `offset_y`, and `rotate_deg` relative to the inner coin diameter
    (or full `2 * r_cut` diameter for `source_type == "text"` / `mask_mode == "rim_only"` so text
    coordinates match physical coin mm 1:1 on both rim and field).
    """
    full_cut_span = (layer.source_type == "text") or (layer.mask_mode == "rim_only")
    return SideReliefSetup(
        source_type="function",
        func_mode=layer.mode,
        func_code=layer.code,
        func_params=list(layer.params),
        func_range_mode=layer.range_mode,
        func_range_min=float(layer.range_min),
        func_range_max=float(layer.range_max),
        func_supersample=layer.supersample,
        scale_pct=float(layer.scale_pct),
        aspect_ratio_x=1.0,
        offset_x=float(layer.offset_x),
        offset_y=float(layer.offset_y),
        rotate_deg=float(layer.rotate_deg),
        tile_input=bool(layer.tile_input),
        tile_mirror=bool(layer.tile_mirror),
        z_floor_pct=0.0,
        invert_z=False,
        add_coin_rim=False if full_cut_span else bool(side_setup.add_coin_rim),
        rim_width=0.0 if full_cut_span else float(side_setup.rim_width),
    )


def overlay_layer_raster_key(side_setup: SideReliefSetup, layer: OverlayLayer) -> str:
    return raster_key(layer.mode, layer.code, layer.params)


def overlay_layer_uses_client_raster(layer: OverlayLayer) -> bool:
    if layer.source_type in ("image", "text"):
        return False
    return layer.mode != "simple" and not (gpu_available() and rust_has("func_eval_grid"))


def overlay_proxy_setup(setup: SideReliefSetup) -> SideReliefSetup:
    """
    Build a coin-centered `SideReliefSetup` proxy representing the legacy overlay function so it can reuse
    the exact same evaluation, range-detection, and client-raster pipeline as primary function reliefs.
    Affine is `[1/R_ov, 0, 0, 0, 1/R_ov, 0]` with `R_ov = (inner_diam / 2) * max(scale_pct/100, 1e-4)`.
    """
    return SideReliefSetup(
        source_type="function",
        func_mode=setup.func_overlay_mode,
        func_code=setup.func_overlay_code,
        func_params=list(setup.func_overlay_params),
        func_range_mode=setup.func_overlay_range_mode,
        func_range_min=float(setup.func_overlay_range_min),
        func_range_max=float(setup.func_overlay_range_max),
        func_supersample=setup.func_overlay_supersample,
        scale_pct=float(setup.func_overlay_scale_pct),
        aspect_ratio_x=1.0,
        offset_x=float(setup.func_overlay_offset_x),
        offset_y=float(setup.func_overlay_offset_y),
        rotate_deg=float(setup.func_overlay_rotate_deg),
        tile_input=bool(setup.func_overlay_tile_input),
        tile_mirror=bool(setup.func_overlay_tile_mirror),
        z_floor_pct=0.0,
        invert_z=False,
        add_coin_rim=bool(setup.add_coin_rim),
        rim_width=float(setup.rim_width),
    )


def overlay_raster_key(setup: SideReliefSetup) -> str:
    return raster_key(setup.func_overlay_mode, setup.func_overlay_code, setup.func_overlay_params)


def overlay_uses_client_raster(setup: SideReliefSetup) -> bool:
    if setup.func_overlay_source_type == "image":
        return False
    return setup.func_overlay_mode != "simple" and not (gpu_available() and rust_has("func_eval_grid"))


def overlay_function_relief_on_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    cut_mask: np.ndarray,
    inner_diam: float,
    setup: SideReliefSetup,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
) -> FunctionReliefResult:
    proxy = overlay_proxy_setup(setup)
    return function_relief_on_grid(
        xs,
        ys,
        cut_mask,
        float(inner_diam),
        proxy,
        base_z=base_z,
        relief_depth_mm=float(relief_depth_mm),
    )


def apply_function_overlay(
    base_norm: np.ndarray,
    grid: Any,
    side_setup: SideReliefSetup,
    blank: Any,
    inner_diam: float,
    overlay_image: Optional[np.ndarray] = None,
    overlay_images: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Composite one or more function / texture image overlay layers onto `base_norm`
    (already in [0, 1], post base invert_z/z_floor_pct).
    Matches Rust `coincam-wasm` multi-layer overlay formulas 1:1.
    """
    orig_base = np.asarray(base_norm, dtype=np.float32).copy()
    layers = side_setup.effective_overlay_layers()
    if not layers:
        return orig_base

    cur = orig_base.copy()
    cut_mask = grid.cut_mask
    relief_depth = max(float(side_setup.relief_depth), 1e-6)

    for layer in layers:
        if layer.mask_mode == "rim_only" or layer.blend == "anisotropic":
            # Rim-only layers are composited AFTER the raised coin rim in build_target_surface_z;
            # Anisotropic blend layers leave target_z completely flat and drive groove orientation instead.
            continue
        proxy = overlay_layer_proxy_setup(side_setup, layer)
        if layer.source_type in ("image", "text"):
            img = None
            if overlay_images is not None:
                img = overlay_images.get(layer.id)
            if img is None and layer.source_type == "image":
                img = overlay_image
            if img is None:
                continue
            from .geometry import sample_image_relief_transformed

            img_arr = np.asarray(img, dtype=np.float32)
            if layer.image_invert:
                # Invert before sampling so pixels outside the image footprint stay 0 when tile_input=False and scale_pct<100%
                img_arr = np.clip(np.float32(1.0) - img_arr, np.float32(0.0), np.float32(1.0))
            ov = sample_image_relief_transformed(img_arr, grid, setup=proxy)
            is_signed = False
        else:
            res = function_relief_on_grid(
                grid.xs,
                grid.ys,
                cut_mask,
                float(inner_diam),
                proxy,
                base_z=orig_base,
                relief_depth_mm=float(side_setup.relief_depth),
            )
            if res.errors or res.needs_client_raster:
                continue
            ov = res.norm
            is_signed = res.range_info.mode == "signed"

        w = np.float32(float(layer.depth_mm) / relief_depth)

        # Evaluate mask against orig_base so earlier layers do not bleed into later layers' masks
        eff_mask_mode = layer.mask_mode
        if eff_mask_mode in ("field_only", "model_only"):
            thresh = np.float32(layer.field_threshold)
            feather = float(layer.field_feather)
            if feather <= 1e-6:
                smooth = (orig_base > thresh).astype(np.float32)
            else:
                t = np.clip((orig_base - thresh) / np.float32(feather), np.float32(0.0), np.float32(1.0))
                smooth = t * t * (np.float32(3.0) - np.float32(2.0) * t)
            if eff_mask_mode == "field_only":
                mask = np.float32(1.0) - smooth
            else:
                mask = smooth
        else:
            mask = np.float32(1.0)

        blend = layer.blend
        if blend == "add":
            if is_signed:
                delta = (np.float32(2.0) * ov - np.float32(1.0)) * w
            else:
                delta = ov * w
            out = cur + mask * delta
        elif blend == "subtract":
            out = cur - mask * ov * w
        elif blend == "max":
            out = np.maximum(cur, mask * ov * w)
        elif blend == "multiply":
            w_clamped = np.float32(min(max(float(w), 0.0), 1.0))
            factor = np.float32(1.0) + mask * (ov - np.float32(1.0)) * w_clamped
            out = cur * factor
        else:
            out = cur.copy()

        if layer.clamp_mode == "autofit":
            if np.any(cut_mask):
                cvals = out[cut_mask]
                vmin = float(cvals.min())
                vmax = float(cvals.max())
                span = vmax - vmin
                if span > 1e-6:
                    out = (out - np.float32(vmin)) * np.float32(1.0 / span)
                np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
        else:
            np.clip(out, np.float32(0.0), np.float32(1.0), out=out)

        cur = np.where(cut_mask, out, np.float32(0.0)).astype(np.float32, copy=False)

    return cur


def evaluate_anisotropic_overlay_layers(
    base_norm: np.ndarray,
    grid: Any,
    side_setup: SideReliefSetup,
    region_filter: Optional[str] = None,
    overlay_image: Optional[np.ndarray] = None,
    overlay_images: Optional[Dict[str, np.ndarray]] = None,
    clearance_mm: float = 0.0,
) -> List[Tuple[OverlayLayer, np.ndarray, np.ndarray]]:
    """
    Evaluate each enabled `blend == "anisotropic"` overlay layer individually (supporting
    `function`, `image`, and `text` sources with their scale/offset/rotate/tile/range/invert
    settings) and return a list of `(layer, ov_scalar: float32[ny, nx], layer_mask: uint8[ny, nx])`
    in bottom-to-top compositing order.

    - When `region_filter` is `None` (side-level preview), returns ALL enabled
      `blend == "anisotropic"` layers on the side.
    - When `region_filter == "rim_only"`, selects only `mask_mode == "rim_only"` layers.
    - When `region_filter == "all"`, selects non-`rim_only` layers.
    - When `region_filter` is `"field_only"` or `"model_only"`, selects layers with that `mask_mode`.
    """
    layers = [l for l in side_setup.effective_overlay_layers() if l.blend == "anisotropic"]
    if not layers:
        return []

    if region_filter is not None:
        if region_filter == "rim_only":
            layers = [l for l in layers if l.mask_mode == "rim_only"]
        elif region_filter == "all":
            layers = [l for l in layers if l.mask_mode != "rim_only"]
        else:
            layers = [l for l in layers if l.mask_mode == region_filter]
        if not layers:
            return []

    orig_base = np.asarray(base_norm, dtype=np.float32)
    cut_mask = grid.cut_mask
    has_rim = bool(side_setup.add_coin_rim and float(side_setup.rim_width) > 0.0)
    r_outer = float(grid.cut_radius)
    r_inner = max(0.0, r_outer - float(side_setup.rim_width)) if has_rim else r_outer
    inner_diam = max(1e-3, 2.0 * r_inner)
    full_diam = max(1e-3, 2.0 * r_outer)
    eff_clear = max(0.0, float(clearance_mm))

    results: List[Tuple[OverlayLayer, np.ndarray, np.ndarray]] = []

    for layer in layers:
        proxy = overlay_layer_proxy_setup(side_setup, layer)
        if layer.source_type in ("image", "text"):
            img = None
            if overlay_images is not None:
                img = overlay_images.get(layer.id)
            if img is None and layer.source_type == "image":
                img = overlay_image
            if img is None:
                continue
            from .geometry import sample_image_relief_transformed

            img_arr = np.asarray(img, dtype=np.float32)
            if layer.image_invert:
                img_arr = np.clip(np.float32(1.0) - img_arr, np.float32(0.0), np.float32(1.0))
            ov = sample_image_relief_transformed(img_arr, grid, setup=proxy)
        else:
            base_diam = full_diam if layer.mask_mode == "rim_only" else inner_diam
            res = function_relief_on_grid(
                grid.xs,
                grid.ys,
                cut_mask,
                base_diam,
                proxy,
                base_z=orig_base,
                relief_depth_mm=float(side_setup.relief_depth),
            )
            if res.errors or res.needs_client_raster:
                continue
            ov = res.norm

        ov = np.clip(np.nan_to_num(ov.astype(np.float32, copy=False), nan=0.0), 0.0, 1.0)

        if layer.mask_mode == "rim_only":
            if has_rim:
                r_lo = r_inner + eff_clear
                r_hi = r_outer - eff_clear
                if r_lo < r_hi:
                    layer_mask = cut_mask & (grid.radius_map >= r_lo) & (grid.radius_map <= r_hi)
                else:
                    layer_mask = np.zeros(grid.shape, dtype=bool)
            else:
                layer_mask = np.zeros(grid.shape, dtype=bool)
        else:
            base_m = cut_mask & (grid.radius_map < r_inner) if has_rim else cut_mask.copy()
            thresh = np.float32(layer.field_threshold)
            if layer.mask_mode == "field_only":
                layer_mask = base_m & (orig_base <= thresh)
            elif layer.mask_mode == "model_only":
                layer_mask = base_m & (orig_base > thresh)
            else:
                layer_mask = base_m

        layer_scalar = np.where(layer_mask, ov, np.float32(0.0)).astype(np.float32, copy=False)
        layer_mask_u8 = np.where(layer_mask, np.uint8(1), np.uint8(0)).astype(np.uint8, copy=False)
        results.append((layer, layer_scalar, layer_mask_u8))

    return results


def evaluate_anisotropic_overlay_field(
    base_norm: np.ndarray,
    grid: Any,
    side_setup: SideReliefSetup,
    region_filter: Optional[str] = None,
    overlay_image: Optional[np.ndarray] = None,
    overlay_images: Optional[Dict[str, np.ndarray]] = None,
    clearance_mm: float = 0.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Evaluate enabled `blend == "anisotropic"` overlay layers and composite them into
    `(aniso_scalar_norm: float32[ny, nx], aniso_overlay_mask: uint8[ny, nx])`.
    Returns `None` if no matching enabled `blend == "anisotropic"` layers exist.
    """
    per_layer = evaluate_anisotropic_overlay_layers(
        base_norm,
        grid,
        side_setup,
        region_filter=region_filter,
        overlay_image=overlay_image,
        overlay_images=overlay_images,
        clearance_mm=clearance_mm,
    )
    if not per_layer:
        return None
    out_scalar = np.zeros(grid.shape, dtype=np.float32)
    out_mask = np.zeros(grid.shape, dtype=np.uint8)
    for _layer, layer_scalar, layer_mask_u8 in per_layer:
        active = layer_mask_u8 > 0
        out_scalar = np.where(active, layer_scalar, out_scalar)
        out_mask = np.where(active, np.uint8(1), out_mask)
    return out_scalar.astype(np.float32, copy=False), out_mask.astype(np.uint8, copy=False)
