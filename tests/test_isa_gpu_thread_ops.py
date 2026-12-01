# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A GPU thread's elementwise op with no SIMT row is answered as plain C, not refused: E3 agents ask for sqrt and max
on sm90 and gfx942 (graupel, FlashAttention), and a refusal there costs a call for nothing."""

import pytest

from alloy.isa.ask import Feasible, Infeasible, Operand, Request, Why, ask


@pytest.mark.parametrize(
    ("target", "op", "dtype", "spelling"),
    [("sm90", "sqrt", "f32", "sqrtf(x)"), ("gfx942", "max", "f64", "fmax(x, y)"), ("sm90", "mul", "f32", "x * y"),
     ("gfx942", "abs", "f32", "fabsf(x)")],
)  # fmt: skip
def test_an_elementwise_op_without_a_row_is_plain_c_on_the_thread(
    target: str, op: str, dtype: str, spelling: str
) -> None:
    # reproducer: these were refused with "no cuda row for sqrt" and no nearest request
    sut = ask(Request(target, op, {"x": Operand("register", dtype)}), verify=False)

    assert isinstance(sut, Feasible) and sut.unit == "thread", sut
    assert [s.spelling for s in sut.steps] == [spelling]


def test_a_half_precision_elementwise_op_is_refused_with_the_f32_conversion_and_the_pair_row() -> None:
    sut = ask(Request("sm90", "add", {"x": Operand("register", "f16")}), verify=False)

    assert isinstance(sut, Infeasible) and sut.why is Why.ELEMENT_TYPE
    assert sut.nearest == ("x register:f32",) and "add_half2" in sut.reason
