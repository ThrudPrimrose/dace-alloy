# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Tensix eval set: which bench kernels the host contract runs, as whole-array programs."""

import ast
import dataclasses
import json
import pathlib

import pytest

from alloy.hb_plugin import eval_set
from alloy.hb_plugin.eval_set import Refused, Task, admit

ROOT = pathlib.Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("kernel", "kind", "inputs", "program"),
    [
        ("tsvc_2_s1351", "map", ["b", "c"], ("a = (b + c)",)),
        ("tsvc_2_s311", "reduce", ["a"], ("sum_out = sum(a)",)),
        ("transc_log_sincos_sum", "reduce", ["t", "x"], ("out = sum(((log(x) * cos(t)) + sin(t)))",)),
        ("mat_scaled_add", "map", ["A", "B"], ("B = (B + (2.0 * A))",)),  # 2-D, the bench's scalar alpha
        ("tsvc_2_s1112", "map", ["b"], ("a = (b + 1.0)",)),  # a reversed loop
        ("tsvc_2_s251", "map", ["b", "c", "d"], ("s = (b + (c * d))", "a = (s * s)")),  # a scalar temporary
    ],
)
def test_an_admitted_kernel_is_its_program_over_whole_arrays(
    kernel: str, kind: str, inputs: list[str], program: tuple[str, str] | tuple[str]
) -> None:
    sut = admit(kernel)

    assert (sut.kind, [name for name, *_ in sut.inputs], sut.program) == (kind, inputs, program)


def test_an_input_keeps_the_benchs_domain() -> None:
    (x,) = admit("transc_sin_wide").inputs

    assert x == ("x", -100.0, 100.0)


@pytest.mark.parametrize(
    ("kernel", "why"),
    [
        ("tsvc_2_s1113", "nest's index"),  # a[i] = a[LEN_1D // 2] + b[i]
        ("tsvc_2_vsumr", "not"),  # one sum per row
        ("icon_aes_graupel", "not"),  # helpers and np.where, not the Tensix table
    ],
)
def test_a_kernel_outside_the_contract_is_refused_with_where(kernel: str, why: str) -> None:
    with pytest.raises(Refused, match=why):
        admit(kernel)


def test_the_set_holds_no_dev_kernel_and_one_kernel_per_program() -> None:
    tasks, refused = eval_set.admitted()

    names = {t.name for t in tasks}
    assert not names & eval_set.DEV
    assert refused["tsvc_2_vpv"] == "the same program as tsvc_2_s1351"  # a = a + b in place, as a = b + c
    assert len({eval_set.shape_of(t) for t in tasks}) == len(tasks)


def test_the_admitted_tasks_are_the_frozen_tasks_of_the_study() -> None:
    # Reproducer: bench 1.2.1 changed the three sums to row sums, and the study lost them.
    frozen = json.loads((ROOT / "agents" / "tensix" / "agents" / "tasks.json").read_text())

    sut = [dataclasses.asdict(t) for t in eval_set.admitted()[0]]

    assert json.loads(json.dumps(sut)) == frozen


def test_a_temporary_copied_into_the_output_is_the_output() -> None:
    assert eval_set.without_copies(["s = sum(a)", "sum_out = s"]) == ["sum_out = sum(a)"]


def test_two_kernels_differing_only_in_domain_are_two_tasks() -> None:
    small, wide = admit("transc_sin_small"), admit("transc_sin_wide")

    assert small.program == wide.program
    assert eval_set.shape_of(small) != eval_set.shape_of(wide)


def test_a_task_round_trips_through_its_shape() -> None:
    task = Task("k", "map", (("p", 0.0, 1.0), ("q", 0.0, 1.0)), "r", ("r = (p * q)",))
    renamed = Task("k2", "map", (("u", 0.0, 1.0), ("v", 0.0, 1.0)), "w", ("w = (u * v)",))

    assert eval_set.shape_of(task) == eval_set.shape_of(renamed)


def test_the_draw_is_seeded_and_skips_what_keep_refuses() -> None:
    first = eval_set.draw("cpu", 5, lambda name: "tsvc" not in name)

    assert first == eval_set.draw("cpu", 5, lambda name: "tsvc" not in name)
    assert len(first) == 5 and not any("tsvc" in name for name in first)
    assert set(first) <= set(eval_set.pool())
    assert not {name.rsplit("/", 1)[-1] for name in eval_set.pool()} & eval_set.DEV


def test_a_temporary_updated_in_place_in_a_loop_is_read_back_as_itself() -> None:
    # Reproducer (never remove): ``t += e`` read ``t`` through an ast.Name with no ctx, which Indexed then read.
    (sut,) = ast.parse(
        "def k(a, b, c, n):\n    for i in range(n):\n        t = a[i]\n        t += b[i]\n        c[i] = t\n"
    ).body
    assert isinstance(sut, ast.FunctionDef)

    assert list(eval_set.statements(sut, {})) == [
        ("t", "a", {"a"}, False),
        ("t", "(t + b)", {"t", "b"}, False),
        ("c", "t", {"t"}, False),
    ]


SHAPES = {"a": ["n"], "b": ["n"], "out": ["1"]}


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ("    for i in range(n - 1):\n        a[i] = b[i]\n", r"loops to n - 1 over a, declared as \(n\)"),
        ("    s = 1.0\n    for i in range(n):\n        s = s + b[i]\n    out[0] = s\n", "s starts from 1.0"),
        ("    s = 0.0\n    for i in range(n):\n        s = max(s, b[i])\n    out[0] = s\n", "s starts from 0.0"),
    ],
)
def test_a_partial_loop_and_a_start_the_program_leaves_out_are_refused(body: str, why: str) -> None:
    """Reproducer (never remove): a loop to ``n - 1`` became a whole-array statement, and a start value was dropped."""
    (fn,) = ast.parse(f"def k(a, b, out, n):\n{body}").body
    assert isinstance(fn, ast.FunctionDef)

    with pytest.raises(Refused, match=why):
        eval_set.as_task("k", fn, {}, SHAPES, {})


def test_a_whole_loop_and_a_neutral_start_are_admitted() -> None:
    (fn,) = ast.parse(
        "def k(b, out, n):\n    s = 0.0\n    for i in range(n):\n        s = s + b[i]\n    out[0] = s\n"
    ).body
    assert isinstance(fn, ast.FunctionDef)

    sut = eval_set.as_task("k", fn, {}, SHAPES, {})

    assert (sut.kind, sut.program) == ("reduce", ("out = sum(b)",))
