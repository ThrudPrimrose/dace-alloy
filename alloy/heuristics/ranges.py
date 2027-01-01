# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether every libm call of a scope provably stays inside a rung's contract, by interval arithmetic over the scope's
tasklets from the inputs' declared ranges.

A declared range is the caller's statement of an input's values (the bench manifest's ``domain`` of an argument). The
proof runs over Python tasklets: constants, the declared inputs, sums, differences, products, quotients by a range
that excludes zero, integer powers, and functions monotone on their range. A value has no proven range when it comes
from an undeclared input, a symbol, a container the scope both reads and writes outside its transients, an
accumulation (a write-conflict resolution), a library node, a tasklet in another language, or a value that does not
settle in a few rounds (a sum over a loop's iterations), and neither has a value computed from it. A rung's contract is read from its kernel's ``contract`` text (:func:`contract`), so
the documentation and the check cannot differ."""

import ast
import itertools
import math
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import dace
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil

from alloy.frontend.scopes import Scope
from alloy.isa import approximation, mathkernels

__all__ = ["Interval", "contract", "declared", "proof_gap", "scope_ranges", "unread_calls"]

#: The largest finite double: a declared sign domain is finite but unbounded.
BIG = sys.float_info.max
#: Rounds a container's range may widen before every range that still changes is given up as unproven.
ROUNDS = 8
#: The smallest positive normal per dtype.
NORMAL = {"f64": sys.float_info.min, "f32": 1.1754943508222875e-38}
#: The largest finite value per dtype.
LARGEST = {"f64": BIG, "f32": 3.4028234663852886e38}


@dataclass(slots=True, frozen=True)
class Interval:
    """The closed range ``[lo, hi]`` of a value; an infinite end means the value may be infinite."""

    lo: float
    hi: float

    def within(self, other: "Interval") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi

    def join(self, other: "Interval") -> "Interval":
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def unbounded(self) -> bool:
        return math.isinf(self.lo) or math.isinf(self.hi)

    def computed(self, largest: float) -> "Interval":
        """The range as arithmetic whose largest finite value is ``largest`` leaves it: an end past that overflows."""
        lo, hi = (math.copysign(math.inf, v) if abs(v) > largest else v for v in (self.lo, self.hi))
        return Interval(lo, hi)

    def clipped(self, largest: float) -> "Interval":
        """The finite values of the range that do not exceed ``largest``."""
        lo, hi = (min(max(v, -largest), largest) for v in (self.lo, self.hi))
        return Interval(lo, hi)

    def text(self) -> str:
        return f"[{self.lo:.6g}, {self.hi:.6g}]"


EVERYTHING = Interval(-math.inf, math.inf)

#: A bench sign domain as a range (``positive`` admits only normals: the bench nudges a drawn zero to one).
SIGNS = {
    "positive": Interval(sys.float_info.min, BIG),
    "nonneg": Interval(0.0, BIG),
    "negative": Interval(-BIG, -sys.float_info.min),
    "nonpos": Interval(-BIG, 0.0),
}


def declared(domains: Mapping[str, object]) -> dict[str, Interval]:
    """Each input's range from a manifest's ``domain`` entries (a sign name or ``[low, high]``); ``any`` and
    ``None`` declare nothing."""
    out: dict[str, Interval] = {}
    for name, domain in domains.items():
        if isinstance(domain, str) and domain in SIGNS:
            out[name] = SIGNS[domain]
        elif isinstance(domain, list | tuple) and len(domain) == 2:
            lo, hi = (float(v) for v in domain)
            out[name] = Interval(min(lo, hi), max(lo, hi))
    return out


BOUND = re.compile(r"^\|x\| <= ([0-9.eE+-]+)$")
SPAN = re.compile(r"^(-?[0-9.eE+-]+) <= x <= (-?[0-9.eE+-]+)$")
ABOVE = re.compile(r"^x > (-?[0-9.eE+-]+)$")


def contract(text: str, dtype: str) -> Interval | None:
    """The argument range a one-argument kernel's ``contract`` text admits; ``None`` for a contract over two
    arguments, which no range proves here."""
    if text in ("any input", "|x| <= 1 or NaN out"):  # outside [-1, 1] the kernel answers NaN, as libm does
        return EVERYTHING
    parts = [p.strip() for p in text.split(",")]
    if parts[0] != "finite":
        return None
    rest = ", ".join(parts[1:])
    if not rest:
        return Interval(-LARGEST[dtype], LARGEST[dtype])
    if rest == "positive, normal":
        return Interval(NORMAL[dtype], LARGEST[dtype])
    if (m := BOUND.match(rest)) is not None:
        return Interval(-float(m.group(1)), float(m.group(1)))
    if (m := SPAN.match(rest)) is not None:
        return Interval(float(m.group(1)), float(m.group(2)))
    if (m := ABOVE.match(rest)) is not None:
        return Interval(math.nextafter(float(m.group(1)), math.inf), LARGEST[dtype])
    raise ValueError(f"contract {text!r} is in no form the range proof reads")


def safe(f: Callable[[float], float], x: float, neg_overflow: bool = False) -> float:
    try:
        return f(x)
    except OverflowError:
        return -math.inf if neg_overflow and x < 0 else math.inf
    except ValueError:
        return math.nan


def monotone(
    f: Callable[[float], float],
    x: Interval,
    low: float = -math.inf,
    *,
    open_low: bool = False,
    neg_overflow: bool = False,
) -> Interval | None:
    """``f`` over ``x`` for an increasing ``f`` defined from ``low`` on (strictly above ``low`` when ``open_low``)."""
    if x.lo < low or (open_low and x.lo <= low):
        return None
    lo, hi = safe(f, x.lo, neg_overflow), safe(f, x.hi, neg_overflow)
    return None if math.isnan(lo) or math.isnan(hi) else Interval(lo, hi)


def product(a: Interval, b: Interval) -> Interval | None:
    """``a * b``, or None when it may be NaN: zero times a value that may be infinite."""
    if (a.unbounded() and b.lo <= 0 <= b.hi) or (b.unbounded() and a.lo <= 0 <= a.hi):
        return None
    ends = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
    return Interval(min(ends), max(ends))


#: Calls the proof evaluates: monotone increasing ones from where they are defined, and bounded ones.
INCREASING: dict[str, tuple[Callable[[float], float], float, bool, bool]] = {
    "exp": (math.exp, -math.inf, False, False),
    "exp2": (lambda v: 2.0**v, -math.inf, False, False),
    "expm1": (math.expm1, -math.inf, False, False),
    "log": (math.log, 0.0, True, False),
    "log2": (math.log2, 0.0, True, False),
    "log10": (math.log10, 0.0, True, False),
    "log1p": (math.log1p, -1.0, True, False),
    "sqrt": (math.sqrt, 0.0, False, False),
    "cbrt": (lambda v: math.copysign(abs(v) ** (1 / 3), v), -math.inf, False, True),
    "tanh": (math.tanh, -math.inf, False, False),
    "atan": (math.atan, -math.inf, False, False),
    "sinh": (math.sinh, -math.inf, False, True),
}
BOUNDED = {"sin": Interval(-1.0, 1.0), "cos": Interval(-1.0, 1.0)}
IDENTITY = frozenset({"float", "double", "float64", "float32"})


#: NumPy's names of libm functions.
NUMPY_NAMES = {f"arc{fn}": f"a{fn}" for fn in ("sin", "cos", "tan", "sinh", "cosh", "tanh")} | {"power": "pow"}


def call_name(func: ast.expr) -> str:
    """The libm name a call spells, in f64."""
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    name = NUMPY_NAMES.get(name, name)
    return name[:-1] if name.endswith("f") and name[:-1] in mathkernels.functions() else name


@dataclass(slots=True)
class Evaluation:
    """One tasklet's evaluation: the range of every name it binds, each libm call's argument ranges, and the largest
    finite value of its arithmetic."""

    names: dict[str, Interval | None]
    calls: list[tuple[str, tuple[Interval | None, ...]]]
    largest: float = BIG


def expression(e: ast.expr, ev: Evaluation) -> Interval | None:
    """``e``'s range, ``None`` when unproven."""
    x = exact(e, ev)
    return None if x is None else x.computed(ev.largest)


def exact(e: ast.expr, ev: Evaluation) -> Interval | None:
    """``e``'s range before its own operation overflows, ``None`` when unproven."""
    if isinstance(e, ast.Constant) and isinstance(e.value, int | float) and not isinstance(e.value, bool):
        return Interval(float(e.value), float(e.value))
    if isinstance(e, ast.Name):
        return ev.names.get(e.id)
    if isinstance(e, ast.Subscript):
        return expression(e.value, ev)
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub | ast.UAdd):
        x = expression(e.operand, ev)
        return None if x is None else x if isinstance(e.op, ast.UAdd) else Interval(-x.hi, -x.lo)
    if isinstance(e, ast.BinOp):
        return binary(e, ev)
    if isinstance(e, ast.Call):
        return called(e, ev)
    visit_parts(e, ev)
    return None


def visit_parts(e: ast.expr, ev: Evaluation) -> None:
    """Records the calls inside a branch or a comparison, which has no range itself."""
    for part in ast.iter_child_nodes(e):
        if isinstance(part, ast.expr):
            expression(part, ev)


def int_power(a: Interval, k: int) -> Interval:
    """Closed-form interval for ``a ** k`` (``k >= 0`` integer) without O(k) iteration or ``0 * inf`` NaN."""
    if k == 0:
        return Interval(1.0, 1.0)
    lo = safe(lambda v: v**k, a.lo, neg_overflow=k % 2 == 1)
    hi = safe(lambda v: v**k, a.hi, neg_overflow=k % 2 == 1)
    if k % 2 == 0:
        return Interval(0.0, max(lo, hi)) if a.lo <= 0.0 <= a.hi else Interval(min(lo, hi), max(lo, hi))
    return Interval(lo, hi)


def int_exponent(e: ast.BinOp) -> int | None:
    """The literal integer exponent of a power, None for any other operation or exponent."""
    k = e.right.value if isinstance(e.op, ast.Pow) and isinstance(e.right, ast.Constant) else None
    return k if isinstance(k, int) and not isinstance(k, bool) else None


def total(a: Interval, b: Interval) -> Interval | None:
    """``a + b``, or None when it may be NaN: the sum of two opposite infinities."""
    if (math.inf in (a.hi, a.lo) and -math.inf in (b.lo, b.hi)) or (
        -math.inf in (a.lo, a.hi) and math.inf in (b.hi, b.lo)
    ):
        return None
    return Interval(a.lo + b.lo, a.hi + b.hi)


def binary(e: ast.BinOp, ev: Evaluation) -> Interval | None:
    a = expression(e.left, ev)
    if (k := int_exponent(e)) is not None:
        return None if a is None or k < 0 else int_power(a, k)
    b = expression(e.right, ev)
    if isinstance(e.op, ast.Pow):  # a non-integer power renders as a pow call
        ev.calls.append(("pow", (a, b)))
        return None
    if a is None or b is None:
        return None
    if isinstance(e.op, ast.Add):
        return total(a, b)
    if isinstance(e.op, ast.Sub):
        return total(a, Interval(-b.hi, -b.lo))
    if isinstance(e.op, ast.Mult):
        return product(a, b)
    if isinstance(e.op, ast.Div) and (b.lo > 0 or b.hi < 0):
        return product(a, Interval(1.0 / b.hi, 1.0 / b.lo))
    return None


def called(e: ast.Call, ev: Evaluation) -> Interval | None:
    name = call_name(e.func)
    args = tuple(expression(a, ev) for a in e.args)
    if name in mathkernels.functions():
        ev.calls.append((name, args))
    if len(args) != 1 and name not in ("min", "max", "fmin", "fmax"):
        return None
    if None in args:
        return None
    known = [a for a in args if a is not None]
    if name in ("min", "fmin", "max", "fmax"):
        pick = min if "min" in name else max
        return Interval(pick(a.lo for a in known), pick(a.hi for a in known))
    return unary(name, known[0])


def unary(name: str, x: Interval) -> Interval | None:
    """One-argument call ``name`` over ``x``; None when the proof does not evaluate it."""
    if name in IDENTITY:
        return x
    if name in ("abs", "fabs"):
        return Interval(0.0 if x.lo <= 0 <= x.hi else min(abs(x.lo), abs(x.hi)), max(abs(x.lo), abs(x.hi)))
    if name in BOUNDED:
        return BOUNDED[name] if math.isfinite(x.lo) and math.isfinite(x.hi) else None
    if name in INCREASING:
        f, low, open_low, neg_overflow = INCREASING[name]
        return monotone(f, x, low, open_low=open_low, neg_overflow=neg_overflow)
    return None


def evaluate(tasklet: nodes.Tasklet, inputs: dict[str, Interval | None], largest: float) -> Evaluation | None:
    """The tasklet's statements in order from its inputs' ranges, in arithmetic up to ``largest``; ``None`` for a
    tasklet the proof cannot read."""
    if tasklet.language != dace.Language.Python:
        return None
    ev = Evaluation(dict(inputs), [], largest)
    for statement in ast.parse(tasklet.code.as_string).body:
        if isinstance(statement, ast.Assign):
            value = expression(statement.value, ev)
            for target in statement.targets:
                name = target.value if isinstance(target, ast.Subscript) else target
                if isinstance(name, ast.Name):
                    ev.names[name.id] = value
        elif isinstance(statement, ast.Expr):
            expression(statement.value, ev)
        else:
            return None
    return ev


def unread_calls(tasklet: nodes.Tasklet) -> list[tuple[nodes.Tasklet, str, tuple[Interval | None, ...]]]:
    """Every ladder call of a tasklet the proof cannot read, each with an unproven argument."""
    return [(tasklet, fn, (None,)) for fn in approximation.called_functions(tasklet.code.as_string)]


def largest_value(sdfg: dace.SDFG, containers: Iterable[str]) -> float:
    """The largest finite value arithmetic on ``containers`` holds: f32's as soon as one of them is f32."""
    return LARGEST["f32" if any(sdfg.arrays[name].dtype == dace.float32 for name in containers) else "f64"]


def tasklet_ranges(
    state: dace.SDFGState, node: nodes.Tasklet, known: Mapping[str, Interval | None]
) -> tuple[list[tuple[nodes.Tasklet, str, tuple[Interval | None, ...]]], list[tuple[str, Interval | None]]] | None:
    """The libm calls of tasklet ``node`` with their arguments' ranges, and the range each container it writes gets,
    from the ``known`` ranges of what it reads; None while one of its inputs has no entry yet."""
    reads = [(e.dst_conn, e.data.data) for e in state.in_edges(node) if e.dst_conn and e.data.data]
    if any(name not in known for _, name in reads):
        return None
    out_targets = [
        (e.src_conn, target)
        for e in state.out_edges(node)
        if (target := state.memlet_path(e)[-1].data.data) is not None  # pyright: ignore[reportUnnecessaryComparison] -- DaCe types it without None
    ]
    largest = largest_value(state.sdfg, [name for _, name in (*reads, *out_targets)])
    ev = evaluate(node, {conn: known[name] for conn, name in reads}, largest)
    if ev is None:
        return unread_calls(node), [(target, None) for _, target in out_targets]
    writes = [
        (target, None if conn is None else ev.names.get(conn))  # pyright: ignore[reportUnnecessaryComparison] -- DaCe types it without None
        for conn, target in out_targets
    ]
    return [(node, fn, args) for fn, args in ev.calls], writes


def held(known: dict[str, Interval | None], target: str, value: Interval | None) -> None:
    """Join ``value`` into what ``known`` holds for ``target`` (``None``, unproven, absorbs)."""
    kept = known.get(target, value)
    known[target] = None if value is None or kept is None else kept.join(value)


def starting(
    sdfg: dace.SDFG, states: list[dace.SDFGState], ranges: Mapping[str, Interval]
) -> dict[str, Interval | None]:
    """The start of the proof: the declared ``ranges`` of the inputs nothing writes, and ``None`` for every container
    a reduction or the program's caller writes."""
    writes = [
        (s, e) for s in states for e in s.edges() if isinstance(e.dst, nodes.AccessNode) and e.data.data is not None
    ]
    written = {e.dst.data for _, e in writes}
    unproven = {e.dst.data for _, e in writes if e.data.wcr is not None}
    unproven |= {name for name in written if not sdfg.arrays[name].transient}
    sources = ((e.dst.data, s.memlet_path(e)[0].src) for s, e in writes)
    unproven |= {name for name, source in sources if not isinstance(source, nodes.Tasklet | nodes.AccessNode)}
    known: dict[str, Interval | None] = {
        name: ranges[name].clipped(largest_value(sdfg, [name])) if name in ranges else None
        for name, desc in sdfg.arrays.items()
        if not desc.transient and name not in written
    }
    return known | dict.fromkeys(unproven)


Calls = list[tuple[nodes.Tasklet, str, tuple[Interval | None, ...]]]


def sweep(states: list[dace.SDFGState], known: dict[str, Interval | None]) -> tuple[Calls, list[nodes.Tasklet]]:
    """One round over every state in order: joins each copy's and tasklet's ranges into ``known``. Returns the libm
    calls and the tasklets that read a transient nothing has written yet (retried next round)."""
    calls: Calls = []
    skipped: list[nodes.Tasklet] = []
    for state in states:
        for node in sdutil.dfs_topological_sort(state):
            if isinstance(node, nodes.AccessNode):  # a copy (through any scope): it holds what its source holds
                for e in state.in_edges(node):
                    source = state.memlet_path(e)[0].src
                    if isinstance(source, nodes.AccessNode) and source.data in known:
                        held(known, node.data, known[source.data])
            if not isinstance(node, nodes.Tasklet):
                continue
            found = tasklet_ranges(state, node, known)
            if found is None:
                skipped.append(node)
                continue
            calls += found[0]
            for target, value in found[1]:
                held(known, target, value)
    return calls, skipped


def scope_ranges(sdfg: dace.SDFG, ranges: Mapping[str, Interval]) -> tuple[dict[str, Interval | None], Calls]:
    """Every container's proven range in ``sdfg`` (``None``: unproven) from the declared ``ranges`` of its inputs,
    and every libm call with its arguments' ranges."""
    states = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, dace.SDFGState)]
    known = starting(sdfg, states, ranges)
    calls: Calls = []
    skipped: list[nodes.Tasklet] = []
    for done in itertools.count(1):
        before = dict(known)
        calls, skipped = sweep(states, known)
        if known == before:
            break
        if done >= ROUNDS:  # an unproven range stays so: every later round gives up one more, or is the last
            known |= {name: None for name, value in known.items() if name not in before or before[name] != value}
    return known, calls + [c for t in skipped for c in unread_calls(t)]


def scope_calls(scope: Scope, ranges: Mapping[str, Interval]) -> Calls | None:
    """``scope``'s libm calls with their argument ranges; None when a nested SDFG hides values from the proof."""
    if any(isinstance(n, nodes.NestedSDFG) for n, _ in scope.sdfg.all_nodes_recursive()):
        return None
    return scope_ranges(scope.sdfg, ranges)[1]


def proof_gap(calls: Calls | None, level: str, dtypes: tuple[str, ...]) -> str:
    """Why rung ``level`` is not proven for the calls of :func:`scope_calls` at every one of ``dtypes``, or ``""``."""
    if calls is None:
        return "a nested SDFG's values have no proven range"
    if not calls:
        return "no libm call the proof can read"
    for tasklet, fn, args in calls:
        for dtype in dtypes:
            k = mathkernels.kernel(fn, dtype, level)
            allowed = contract(k.contract, dtype)
            if allowed is None or len(args) != 1:
                return f"{fn} in {tasklet.label}: the {level} contract ({k.contract}) spans two arguments"
            (x,) = args
            if x is None:
                return f"argument of {fn} in {tasklet.label} has no proven range"
            if not x.within(allowed):
                return f"argument of {fn} in {tasklet.label} spans {x.text()}, outside {level} ({k.contract})"
    return ""
