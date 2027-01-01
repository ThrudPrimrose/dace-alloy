# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A rung above ``strict`` is built only where the declared input ranges prove each libm call's contract."""

import math

import dace
import numpy as np
import pytest
from dace.sdfg.state import LoopRegion

from alloy.backend.candidates import Candidate
from alloy.frontend import scopes
from alloy.heuristics import prune, ranges
from alloy.heuristics.ranges import Interval
from alloy.isa import mathkernels
from helpers import MATRIX

N = dace.symbol("N")


@dace.program
def logs(a: dace.float64[N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = np.log(a[i])


@dace.program
def exp_of_difference(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = np.exp(a[i] - b[i])


@dace.program
def exp_in_place(a: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        a[i] = np.exp(a[i])


@dace.program
def log_of_f32_square(a: dace.float32[N], out: dace.float32[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = np.log(a[i] * a[i])


def gap(program: dace.program, declared: dict[str, Interval]) -> str:  # pyright: ignore[reportGeneralTypeIssues] -- test double
    (scope,) = scopes.outline(program.to_sdfg(), MATRIX.libm_calls).scopes
    return dict(prune.facts(scope, declared).rung_gaps)["relaxed"]


def test_log_of_an_input_declared_in_one_to_two_takes_the_rung_and_one_reaching_zero_does_not() -> None:
    assert gap(logs, {"a": Interval(1.0, 2.0)}) == ""
    why = gap(logs, {"a": Interval(0.0, 2.0)})
    assert why.startswith("argument of log in ") and "spans [0, 2], outside relaxed (finite, positive, normal)" in why


def test_exp_of_a_difference_takes_the_rung_when_the_difference_of_the_ranges_is_in_the_contract() -> None:
    assert gap(exp_of_difference, {"a": Interval(-10.0, 10.0), "b": Interval(0.0, 5.0)}) == ""
    assert "spans [-1000, 1000]" in gap(exp_of_difference, {"a": Interval(0.0, 1000.0), "b": Interval(0.0, 1000.0)})


def test_an_f32_product_that_overflows_is_outside_a_finite_contract() -> None:
    """Reproducer (never remove): the proof took f64's largest value for f32 too, so log of an f32 square that
    overflows to infinity took the relaxed rung."""
    assert gap(log_of_f32_square, {"a": Interval(1.0, 1e15)}) == ""
    assert "spans [1, inf]" in gap(log_of_f32_square, {"a": Interval(1.0, 1e30)})


def test_an_f32_value_that_overflows_stays_infinite_through_a_root() -> None:
    """Reproducer (never remove): sqrt(a * a) brought an overflowed f32 square back into the finite range."""
    sdfg = dace.SDFG("rooted")
    for name in ("a", "out"):
        sdfg.add_array(name, [1], dace.float32)
    tasklet_state(sdfg, "use", {"x": "a[0]"}, "r = math.log(math.sqrt(x * x))", "out[0]")

    _, calls = ranges.scope_ranges(sdfg, {"a": Interval(1.0, 1e30)})

    assert {fn: args for _, fn, args in calls}["log"] == (Interval(1.0, math.inf),)


def test_an_undeclared_input_leaves_the_argument_unproven() -> None:
    assert "has no proven range" in gap(exp_of_difference, {"a": Interval(-1.0, 1.0)})


def test_a_call_on_an_array_the_scope_writes_is_unproven_whatever_its_declaration() -> None:
    assert "has no proven range" in gap(exp_in_place, {"a": Interval(-1.0, 1.0)})


def test_a_scope_with_only_finite_inputs_declared_builds_strict_and_never_relaxed() -> None:
    (scope,) = scopes.outline(logs.to_sdfg(), MATRIX.libm_calls).scopes
    relaxed, strict = Candidate("c", "gcc", approx="relaxed"), Candidate("c", "gcc", approx="strict")

    keep, pruned = prune.prune([strict, relaxed], MATRIX, prune.facts(scope), [], ())

    assert keep == [strict]
    assert [(p.candidate, p.reason.split(" in ")[0]) for p in pruned] == [(relaxed, "argument of log")]


def test_every_relaxed_contract_reads_as_a_range_or_as_a_two_argument_contract() -> None:
    """The proof reads the contract text the documentation prints, so the two cannot differ."""
    for (fn, dtype, level), k in mathkernels.load_kernels().items():
        if level == "relaxed":
            sut = ranges.contract(k.contract, dtype)
            assert (sut is None) == (len(k.args) == 2), (fn, dtype, k.contract)


@pytest.mark.parametrize(
    ("domain", "expected"),
    [("positive", ranges.SIGNS["positive"]), ([0.5, -1.5], Interval(-1.5, 0.5)), ("any", None), (None, None)],
)
def test_a_manifest_domain_becomes_a_declared_range(domain: object, expected: Interval | None) -> None:
    assert ranges.declared({"x": domain}).get("x") == expected


def tasklet_state(sdfg: dace.SDFG, name: str, inputs: dict[str, str], code: str, output: str) -> dace.SDFGState:
    """A state with one tasklet: ``inputs`` maps its connectors to memlets, its connector ``r`` writes ``output``."""
    state = sdfg.add_state(name)
    tasklet = state.add_tasklet(name, set(inputs), {"r"}, code)
    for connector, memlet in inputs.items():
        state.add_edge(state.add_read(memlet.partition("[")[0]), None, tasklet, connector, dace.Memlet(memlet))
    state.add_edge(tasklet, "r", state.add_write(output.partition("[")[0]), None, dace.Memlet(output))
    return state


def scope_sdfg(*arrays: str) -> dace.SDFG:
    sdfg = dace.SDFG("ranged")
    sdfg.add_symbol("N", dace.int64)
    for name in arrays:
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_array("t", [1], dace.float64, transient=True)
    return sdfg


# Reproducer: a sum over a loop of N iterations was proven to hold the range of its first rounds, so exp took the
# relaxed rung outside its contract (whole-repository review)
def test_a_sum_over_a_loops_iterations_has_no_proven_range() -> None:
    sdfg = scope_sdfg("a", "out")
    start = tasklet_state(sdfg, "zero", {}, "r = 0.0", "t[0]")
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    add = body.add_tasklet("add", {"q", "v"}, {"r"}, "r = q + v")
    body.add_edge(body.add_read("t"), None, add, "q", dace.Memlet("t[0]"))
    body.add_edge(body.add_read("a"), None, add, "v", dace.Memlet("a[i]"))
    body.add_edge(add, "r", body.add_write("t"), None, dace.Memlet("t[0]"))
    sdfg.add_edge(loop, tasklet_state(sdfg, "use", {"q": "t[0]"}, "r = math.exp(q)", "out[0]"), dace.InterstateEdge())

    known, calls = ranges.scope_ranges(sdfg, {"a": Interval(0.0, 1.0)})

    assert known["t"] is None and [args for _, _, args in calls] == [(None,)]


# Reproducer: a libm call inside a conditional expression, or under NumPy's name, was not checked (whole-repository
# review)
@pytest.mark.parametrize(("code", "function"), [
    ("r = math.exp(x) + (math.log(y) if y > 1 else 0.0)", "log"), ("r = math.exp(x) + numpy.arcsin(y)", "asin"),
])  # fmt: skip
def test_every_libm_call_of_a_tasklet_is_checked(code: str, function: str) -> None:
    sdfg = scope_sdfg("a", "b", "out")
    tasklet_state(sdfg, "use", {"x": "a[0]", "y": "b[0]"}, code, "out[0]")

    _, calls = ranges.scope_ranges(sdfg, {"a": Interval(0.0, 1.0)})

    assert {fn: args for _, fn, args in calls} == {"exp": (Interval(0.0, 1.0),), function: (None,)}


# Reproducer: a container a library node writes kept the range of the tasklet that initializes it (whole-repository
# review)
def test_what_a_library_node_writes_has_no_proven_range() -> None:
    sdfg = scope_sdfg("a", "out")
    first = tasklet_state(sdfg, "zero", {}, "r = 0.0", "t[0]")
    state = sdfg.add_state_after(first, "sum")
    node = state.add_reduce("lambda x, y: x + y", None, 0)
    state.add_edge(state.add_read("a"), None, node, None, dace.Memlet("a[0:N]"))
    state.add_edge(node, None, state.add_write("t"), None, dace.Memlet("t[0]"))

    assert ranges.scope_ranges(sdfg, {"a": Interval(0.0, 1.0)})[0]["t"] is None
