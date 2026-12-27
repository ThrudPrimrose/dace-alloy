# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducers (never remove): programs for which a tile backend once generated code that left a part of them out."""

import struct
from collections.abc import Callable
from typing import Literal, cast

import dace
import numpy
import pytest
from dace.frontend.python.parser import DaceProgram
from dace.libraries.blas import MatMul
from dace.libraries.comm.nodes import Allgather, Allreduce
from dace.libraries.standard.nodes import Reduce, Scan
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.scan import ScanOp
from dace.memlet import Memlet
from dace.subsets import Range

from alloy import tilelower
from alloy.gate.programs import allreduce, axpy, collective_cases, vadd
from alloy.targets.softhier import harness
from alloy.targets.softhier.lower import passes, program
from alloy.targets.tensix.lower.backend import code

Target = Literal["softhier", "tensix"]


def product(dtype: dace.typeclass, **properties: object) -> dace.SDFG:
    sdfg = dace.SDFG("product")
    state = sdfg.add_state()
    node = MatMul("mm", **properties)  # pyright: ignore[reportArgumentType] -- its properties
    for name in "ABC":
        sdfg.add_array(name, (64, 64), dtype)
    for name, conn in (("A", "_a"), ("B", "_b")):
        state.add_edge(state.add_read(name), None, node, conn, Memlet(f"{name}[0:64, 0:64]"))
    state.add_edge(node, "_c", state.add_write("C"), None, Memlet("C[0:64, 0:64]"))
    return sdfg


@pytest.mark.parametrize(("target", "dtype"), [("softhier", dace.float16), ("tensix", dace.float32)])
@pytest.mark.parametrize(("name", "value"), [("alpha", 2), ("transA", True)])
def test_a_matmul_property_the_kernel_ignores_is_refused(
    target: Target, dtype: dace.typeclass, name: str, value: object
) -> None:
    with pytest.raises(tilelower.Unsupported, match=f"{name} = {value} has no lowering"):
        tilelower.lower(product(dtype, **{name: value}), target)


@pytest.mark.parametrize("target", ["softhier", "tensix"])
def test_a_maximum_from_a_start_value_is_refused(target: Target) -> None:
    @dace.program
    def largest(x: dace.float32[4096], s: dace.float32[1]) -> None:
        s[:] = numpy.max(x, initial=5.0)

    with pytest.raises(tilelower.Unsupported, match="start value 5.0"):
        tilelower.lower(largest.to_sdfg(simplify=True), target)


def test_the_exact_64_bit_identity_is_a_neutral_start() -> None:
    """Through ``float`` the int64 maximum rounds to 2^63, which is not the identity of a minimum."""
    node = Reduce("least", wcr="lambda a, b: min(a, b)", identity=2**63 - 1)

    tilelower.require_neutral_start(node, dace.typeclass(numpy.int64), tilelower.Unsupported)


def test_a_sum_beside_a_tensix_matmul_is_refused() -> None:
    @dace.program
    def shifted(A: dace.float32[64, 64], B: dace.float32[64, 64], C: dace.float32[64, 64]) -> None:
        C[:] = A @ B + 1.0

    with pytest.raises(tilelower.Unsupported, match="a computation beside"):
        tilelower.lower(shifted.to_sdfg(simplify=True), "tensix")


def collective(name: str) -> dace.SDFG:
    make: Callable[[], dace.SDFG] = next(case.sdfg for case in collective_cases() if case.name == name)
    return make()


def test_a_tensix_collective_from_another_root_than_rank_0_is_refused() -> None:
    sdfg = collective("bcast")
    (root,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    root.code.as_string = "o = 1"

    with pytest.raises(tilelower.Unsupported, match="root"):
        tilelower.lower(sdfg, "tensix")


def test_a_tensix_collective_of_another_ranks_row_is_refused() -> None:
    sdfg = collective("allgather")
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data == "X" and isinstance(edge.dst, dace.nodes.LibraryNode):
                edge.data = Memlet("X[3 - c, 0:1024]")

    with pytest.raises(tilelower.Unsupported, match="not the rank's own row"):
        tilelower.lower(sdfg, "tensix")


@pytest.mark.parametrize("held", ["X", "x"])
def test_a_tensix_collective_fed_another_ranks_row_without_a_copy_node_is_refused(held: str) -> None:
    """The row check read copy nodes only, so rank c sent row c instead of row 3 - c."""
    sdfg = collective("allgather")
    (state,) = sdfg.states()
    (load,) = [n for n in state.nodes() if n.label == "load"]
    (into,), (out,) = state.in_edges(load), state.out_edges(load)
    if held == "x":  # an access-node copy whose memlet names the buffer
        memlet = Memlet("x[0:1024] -> [3 - c, 0:1024]")
    else:
        memlet = Memlet("X[3 - c, 0:1024] -> [0:1024]")
    state.add_edge(into.src, into.src_conn, out.dst, None, memlet)
    state.remove_node(load)

    with pytest.raises(tilelower.Unsupported, match="not the rank's own row"):
        tilelower.lower(sdfg, "tensix")


@pytest.mark.parametrize("target", ["softhier", "tensix"])
def test_a_nonblocking_collective_is_refused(target: Target) -> None:
    sdfg = collective("allgather")
    (node,) = [n for n, _ in sdfg.all_nodes_recursive() if n.label == "allgather"]
    assert isinstance(node, Allgather)
    node.nonblocking = True

    with pytest.raises(tilelower.Unsupported, match="nonblocking = True"):
        tilelower.lower(sdfg, target)


def test_a_temporary_that_a_later_state_reads_is_not_folded_into_its_copy() -> None:
    """``t = sum(x)`` copied to ``s`` and read again: with ``t`` folded away the later read got garbage."""
    sdfg = product(dace.float16)  # pyright: ignore[reportArgumentType] -- DaCe's annotation
    sdfg.arrays["C"].transient = True
    for name in ("S", "R"):
        sdfg.add_array(name, (64, 64), dace.float16)
    (first,) = sdfg.states()
    (relay,) = [n for n in first.data_nodes() if n.data == "C"]
    first.add_nedge(relay, first.add_write("S"), Memlet("C[0:64, 0:64]"))
    later = sdfg.add_state_after(first)
    later.add_nedge(later.add_read("C"), later.add_write("R"), Memlet("C[0:64, 0:64]"))

    passes.expand_whole_array_nodes(sdfg)

    assert any(state.in_degree(n) > 0 for state in sdfg.states() for n in state.data_nodes() if n.data == "C")


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"a": numpy.ones(4096, numpy.float32)}, "no argument a"),
        ({"B": None}, "reads B, which the inputs do not give"),
        ({"B": numpy.ones(1, numpy.float32)}, r"B: given float32 \(1,\)"),
        ({"B": numpy.ones(4096)}, "B: given float64"),
    ],
)
def test_softhier_inputs_that_do_not_fit_the_program_are_refused(
    changed: dict[str, numpy.ndarray | None], reason: str
) -> None:
    ones = numpy.ones(4096, numpy.float32)
    inputs = {name: value for name, value in ({"A": ones, "B": ones} | changed).items() if value is not None}

    with pytest.raises(ValueError, match=reason):
        program.main_unit(vadd.to_sdfg(simplify=True), inputs)


def test_a_softhier_lowering_refuses_a_tensix_argument() -> None:
    with pytest.raises(ValueError, match="SoftHier takes scalars with the program's inputs"):
        tilelower.lower(vadd.to_sdfg(simplify=True), "softhier", {"a": 1.0})  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType] -- the refused call


def test_a_tensix_fill_without_a_value_is_an_error_not_zero() -> None:
    with pytest.raises(ValueError, match="a fill takes a value"):
        code("broadcast", ("_c",), "v08")


def test_a_nonblocking_whole_array_allreduce_is_refused() -> None:
    sdfg = allreduce()
    (node,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Allreduce)]
    node.nonblocking = True

    with pytest.raises(tilelower.Unsupported, match="nonblocking = True"):
        tilelower.lower(sdfg, "softhier")


def test_a_condition_between_softhier_kernels_is_refused() -> None:
    """The generated program calls its kernels in order, whatever the edge between their states says."""
    sdfg = vadd.to_sdfg(simplify=True)
    (last,) = sdfg.sink_nodes()
    sdfg.add_state_after(last)
    (edge,) = sdfg.out_edges(last)
    edge.data = dace.InterstateEdge(assignments={"k": "C[0]"})

    with pytest.raises(tilelower.Unsupported, match="between kernels is not supported"):
        passes.check_top_level(sdfg)


@pytest.mark.parametrize("scalars", [{}, {"alhpa": 2.0, "a": 1.5}])
def test_tensix_scalars_that_are_not_the_programs_are_an_error(scalars: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="scalars takes a value for each of"):
        tilelower.lower(axpy.to_sdfg(simplify=True), "tensix", scalars)


@pytest.mark.parametrize("bound", [2.5, -0.5])
def test_an_int32_compare_with_a_fraction_is_refused(bound: float) -> None:
    """The loop compared with the truncated constant, so ``2 < 2.5`` was false."""

    @dace.program
    def below(x: dace.int32[2048], y: dace.bool_[2048]) -> None:
        y[:] = x < bound

    with pytest.raises(tilelower.Unsupported, match="an int32 loop takes no"):
        tilelower.lower(below.to_sdfg(simplify=True), "softhier")


def test_an_int32_loop_takes_a_whole_float_and_a_map_index() -> None:
    """DaCe's symbols carry no integer assumption, so ``x + i`` was refused, and ``x < 2.0`` with it."""

    @dace.program
    def shifted(x: dace.int32[4, 2048], y: dace.int32[4, 2048]) -> None:
        for i in dace.map[0:4]:
            for j in dace.map[0:2048]:
                y[i, j] = x[i, j] + i

    @dace.program
    def below(x: dace.int32[2048], y: dace.bool_[2048]) -> None:
        y[:] = x < 2.0

    assert "dsh_rvv_add_s_i32(" in tilelower.lower(shifted.to_sdfg(simplify=True), "softhier")
    assert "dsh_rvv_lt_s_i32(" in tilelower.lower(below.to_sdfg(simplify=True), "softhier")


@pytest.mark.parametrize("node", [True, False])
def test_a_copy_beside_a_tensix_matmul_is_refused(node: bool) -> None:
    """``C[0, 0:32] = C[1, 0:32]`` after the product was accepted and left out."""
    sdfg = product(dace.typeclass(numpy.float32))
    state = sdfg.add_state_after(sdfg.sink_nodes()[0])
    source, target = state.add_read("C"), state.add_write("C")
    if node:
        copy = CopyLibraryNode("rows")
        state.add_edge(source, None, copy, "_cpy_in", Memlet("C[1, 0:32]"))
        state.add_edge(copy, "_cpy_out", target, None, Memlet("C[0, 0:32]"))
    else:
        state.add_nedge(source, target, Memlet("C[1, 0:32] -> [0, 0:32]"))

    with pytest.raises(tilelower.Unsupported, match="a copy beside mm"):
        tilelower.lower(sdfg, "tensix")


def test_a_copy_beside_a_tensix_tile_body_is_refused() -> None:
    sdfg = vadd.to_sdfg(simplify=True)
    state = sdfg.add_state_after(sdfg.sink_nodes()[0])
    state.add_nedge(state.add_read("C"), state.add_write("C"), Memlet("C[32:64] -> [0:32]"))

    with pytest.raises(tilelower.Unsupported):
        tilelower.lower(sdfg, "tensix")


def test_a_copy_beside_a_tensix_collective_is_refused() -> None:
    sdfg = collective("allgather")
    state = sdfg.add_state_after(sdfg.sink_nodes()[0])
    state.add_nedge(state.add_read("Y"), state.add_write("Y"), Memlet("Y[1, 0:32] -> [0, 0:32]"))

    with pytest.raises(tilelower.Unsupported, match="a copy beside"):
        tilelower.lower(sdfg, "tensix")


@pytest.mark.parametrize("target", ["softhier", "tensix"])
@pytest.mark.parametrize("kind", ["reduce", "copy"])
def test_a_library_node_that_accumulates_is_refused(target: Target, kind: str) -> None:
    """``s += sum(x)`` and ``y += x`` lost the old value of their output."""
    size = 1 if kind == "reduce" else 4096
    sdfg = dace.SDFG("accumulate")
    sdfg.add_array("x", (4096,), dace.float32)
    sdfg.add_array("y", (size,), dace.float32)
    state = sdfg.add_state()
    add = "lambda a, b: a + b"
    node = Reduce("total", wcr=add, axes=[0], identity=0) if kind == "reduce" else CopyLibraryNode("copy")
    into, out = (None, None) if kind == "reduce" else ("_cpy_in", "_cpy_out")
    state.add_edge(state.add_read("x"), None, node, into, Memlet("x[0:4096]"))
    state.add_edge(node, out, state.add_write("y"), None, Memlet(f"y[0:{size}]", wcr=add))

    with pytest.raises(tilelower.Unsupported, match="accumulating into y"):
        tilelower.lower(sdfg, target)


def test_a_softhier_collective_between_two_element_types_is_refused() -> None:
    """float32 sent into a float16 buffer overran it."""
    sdfg = collective("allgather")
    sdfg.arrays["y"].dtype = dace.float16

    with pytest.raises(tilelower.Unsupported, match="does not convert float to dace::float16"):
        tilelower.lower(sdfg, "softhier")


def test_a_softhier_max_scan_keeps_a_nan() -> None:
    """``x > acc ? x : acc`` dropped it, where NumPy carries it on, in a share and across the clusters."""
    sdfg = dace.SDFG("scan")
    for name in ("x", "y"):
        sdfg.add_array(name, (4096,), dace.float32)
    state = sdfg.add_state()
    node = Scan("scan", op=ScanOp.MAX)
    state.add_edge(state.add_read("x"), None, node, "_scan_in", Memlet("x[0:4096]"))
    state.add_edge(node, "_scan_out", state.add_write("y"), None, Memlet("y[0:4096]"))

    lowered = tilelower.lower(sdfg, "softhier")

    # the first cluster's offset was its own total, so its whole share became the share's maximum
    assert "off = -__builtin_inff();" in lowered and "totals[0]" not in lowered
    assert "acc || " in lowered and "t > off || t != t ? t : off" in lowered


def test_the_softhier_harness_fails_a_result_that_is_nan_on_one_side() -> None:
    """``max`` over the errors skipped a NaN behind the first element."""
    row = {"kind": "binary", "op": "add", "dtype": "f32", "tol": 1e-6}
    want = harness.reference(row)
    words = [struct.unpack("<I", struct.pack("<f", x))[0] for x in want]

    assert harness.compare(row, words, [])[0]
    words[1] = 0x7FC00000
    assert not harness.compare(row, words, [])[0]


N = 4096


@dace.program
def overwritten(x: dace.float32[N], y: dace.float32[N]) -> None:
    y[:] = x * 2
    y[:] = numpy.cumsum(x)


@dace.program
def shifted_sum(x: dace.float32[N], s: dace.float32[1]) -> None:
    s[:] = numpy.sum(x) * 2 + 1


@dace.program
def sum_of_sums(x: dace.float32[N], s: dace.float32[1]) -> None:
    s[:] = numpy.sum(numpy.cumsum(x))


@dace.program
def three_times(x: dace.float32[N], y: dace.float32[N]) -> None:
    for _ in range(3):
        y[:] = y + x


@dace.program
def on_condition(x: dace.float32[N], y: dace.float32[N], a: dace.float32) -> None:
    if a > 0:
        y[:] = x + 1


@dace.program
def first_quarter(x: dace.float32[N], y: dace.float32[N]) -> None:
    for i in dace.map[0:1024]:
        y[i] = x[i] * x[i]


@dace.program
def second_quarter(x: dace.float32[N], y: dace.float32[N]) -> None:
    y[1024:2048] = x[1024:2048] * 2


@dace.program
def partial_sum(x: dace.float32[N], s: dace.float32[1]) -> None:
    s[:] = numpy.sum(x[0:1024])


@dace.program
def running_total(x: dace.float32[N], s: dace.float32[1]) -> None:
    for i in dace.map[0:N]:
        s[0] += x[i]


@dace.program
def lower_half(A: dace.float32[64, 64], B: dace.float32[64, 64], C: dace.float32[128, 64]) -> None:
    C[64:128, :] = A @ B


@dace.program
def square(A: dace.float32[64, 64], C: dace.float32[64, 64]) -> None:
    C[:] = A @ A


@pytest.mark.parametrize(
    "build",
    [overwritten, shifted_sum, sum_of_sums, three_times, on_condition, first_quarter, second_quarter, partial_sum,
     running_total, lower_half, square],
    ids=lambda program: program.name.rsplit("_test_tile_refusals_")[-1],
)  # fmt: skip
def test_a_tensix_program_its_kernels_do_not_compute_is_refused(build: DaceProgram) -> None:
    """Each was accepted, and its kernels computed the tile body or the product alone, over whole arrays."""
    scalars = {"a": -1.0} if build is on_condition else None

    with pytest.raises(tilelower.Unsupported):
        tilelower.lower(build.to_sdfg(simplify=True), "tensix", scalars)


@pytest.mark.parametrize("dtype", [dace.float64, dace.int32])
def test_a_tensix_matmul_of_values_float32_cannot_hold_is_refused(dtype: dace.typeclass) -> None:
    with pytest.raises(tilelower.Unsupported, match="the host moves float32 tiles"):
        tilelower.lower(product(dtype), "tensix")


def test_a_tensix_matmul_reads_its_left_operand_first_whatever_the_declaration_order() -> None:
    """The operands followed the arrays' order, so this computed ``B @ A``."""

    @dace.program
    def swapped(B: dace.float32[64, 64], A: dace.float32[64, 64], C: dace.float32[64, 64]) -> None:
        C[:] = A @ B

    lowered = tilelower.lower(swapped.to_sdfg(simplify=True), "tensix")

    inputs = cast("list[list[object]]", lowered.descriptor["inputs"])
    assert [name for name, *_ in inputs] == ["A", "B"]


def test_a_tensix_collective_over_some_of_the_rows_is_refused() -> None:
    sdfg = collective("allgather")
    (entry,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    entry.map.range = Range([(0, 1, 1)])

    with pytest.raises(tilelower.Unsupported, match="every row is a rank's"):
        tilelower.lower(sdfg, "tensix")
