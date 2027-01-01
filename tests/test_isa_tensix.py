# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Tensix rows: each one recorded as run on ttsim, the lookup answering from those records, and the kernel the
harness builds spelled for the tt-metal version it targets."""

import os
import pathlib
import shutil

import pytest

from alloy.isa.__main__ import main
from alloy.isa.ask import Space
from alloy.targets.tensix import harness as tensix_harness
from alloy.targets.tensix import isa as tensix


def test_every_row_at_each_of_its_dtypes_has_a_passing_run_on_the_pinned_image() -> None:
    verdicts = tensix.verdicts()

    for row in tensix.rows():
        for dtype in tensix.row_dtypes(row):
            if row.pending:  # run by the tensix CI job (below), recorded by the next `verify`
                assert (row.op, dtype, row.unit) not in verdicts
                continue
            verdict = verdicts[(row.op, dtype, row.unit)]
            assert verdict.ok, (row.op, dtype, row.unit, verdict.error)
    assert tensix.recorded()["image"] == tensix.IMAGE


def test_every_row_at_each_of_its_dtypes_has_a_current_run_with_the_cards_tt_metal() -> None:
    """A row edited since its ttsim-0.63 run runs again (agents/tensix/ttsim, then `record063`)."""
    sut = tensix.ttsim063_verdicts()

    assert set(sut) == {(r.op, d, r.unit) for r in tensix.rows() for d in tensix.row_dtypes(r)}
    assert tensix.recorded(tensix.TTSIM063_PATH)["variant"] == "ttsim-0.63"


def test_a_row_failing_with_the_cards_tt_metal_is_refused_with_its_sfpi_kernel_as_the_fix() -> None:
    """An f32 ``log`` request answers with its SFPI kernel rather than ``log_tile``, at any accuracy bound."""
    from alloy.isa.ask import Feasible, Operand, Request, ask

    x = {"x": Operand("tile_register", "f32", (32, 32))}
    for bound in (None, 1e15):  # the SFPI kernel is the answer at any bound
        answer = ask(Request("tensix", "log", x, max_ulp=bound), verify=False)

        assert isinstance(answer, Feasible) and "alloy_log_f32_face" in answer.code, answer
        assert all("log_tile" not in step.spelling for step in answer.steps), answer


def test_a_comparison_is_offered_in_the_cards_spelling_with_the_header_that_declares_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Comparison lookups return tt-metal 0.63 spellings and the header that declares them."""
    main(["lookup", "tensix", "lt", "f32"])

    out = capsys.readouterr().out
    assert "call: sub_binary_tile(0, 1, 0); ltz_tile(0)" in out
    assert '#include "compute_kernel_api/eltwise_unary/comp.h"' in out
    assert "checked on ttsim v1.9.6 with tt-metal 0.63 (the card's)" in out


def test_a_record_of_a_row_changed_since_its_run_is_stale_and_left_out(tmp_path: pathlib.Path) -> None:
    exp = next(r for r in tensix.rows() if r.op == "exp")
    current = tensix.Verdict("exp", "f32", exp.unit, ok=True, rel=1e-7, digest=tensix.digest(exp, "f32"))
    changed = tensix.Verdict("exp", "bf16", exp.unit, ok=False, rel=0.5, digest="0123456789abcdef")
    path = tmp_path / "verified.toml"
    library = tmp_path / "libttsim.so"
    library.write_bytes(b"sim")
    path.write_text(tensix.verdicts_text([current, changed], library, tensix.IMAGE))

    sut = tensix.verdicts(path)

    assert sut == {("exp", "f32", exp.unit): current}


def test_every_card_record_is_of_a_current_row_and_its_verdict_follows_the_rows_bound() -> None:
    recorded = tensix.recorded(tensix.CARD_PATH)["verdicts"]

    sut = tensix.card_verdicts()

    assert len(sut) == len(recorded)
    for verdict in sut.values():
        assert verdict.ok == (verdict.rel is not None and verdict.rel < tensix.TOLERANCE[verdict.dtype]), verdict


def test_the_lookup_prints_the_card_measurement_beside_the_ttsim_run(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["lookup", "tensix", "log", "f32"])

    out = capsys.readouterr().out
    assert code == 0
    assert "verified on ttsim" in out
    assert "measured on a Blackhole card with tt-metal 0.63, the [v06] spelling" in out
    assert "max abs error 0.0165 (OUTSIDE the row's bound" in out


def test_an_fpu_add_reads_tf32_operands_and_an_sfpu_add_keeps_f32() -> None:
    verdicts = tensix.verdicts()

    fpu, sfpu = verdicts[("add", "f32", "FPU")], verdicts[("add", "f32", "SFPU")]

    assert fpu.rel is not None and sfpu.rel is not None
    assert fpu.rel > 1e-5 > 1e-6 > sfpu.rel


def test_the_lookup_offers_both_units_of_an_op_with_their_recorded_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lookup", "tensix", "add", "f32"]) == 0

    printed = capsys.readouterr().out
    assert "FPU (binary)" in printed and "SFPU (binary_sfpu)" in printed
    assert "init: add_tiles_init(c0, c1)" in printed and "add_init(c0, c1)" not in printed  # the card's 0.63 only
    assert printed.count("verified on ttsim") == 2


@pytest.mark.parametrize(
    ("ok", "code", "said"), [(None, 0, "unverified: no recorded run"), (False, 2, "FAILED on ttsim")]
)
def test_the_lookup_exits_2_only_for_a_failed_run_not_for_a_missing_one(
    ok: bool | None, code: int, said: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    row = next(r for r in tensix.rows() if r.op == "exp")
    found = {} if ok is None else {("exp", "f32", row.unit): tensix.Verdict("exp", "f32", row.unit, ok, 0.5, "off")}
    monkeypatch.setattr(tensix, "verdicts", lambda: found)

    assert main(["lookup", "tensix", "exp", "f32"]) == code

    assert said in capsys.readouterr().out


def test_the_lookup_refuses_f64_because_tensix_has_none(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lookup", "tensix", "exp", "f64"]) != 0

    assert "no f64" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("new", "spelled", "absent"),
    [
        (
            True,
            ['#include "api/compute/eltwise_binary.h"', "void kernel_main()", "add_init(c0, c1);"],
            "add_tiles_init",
        ),
        (
            False,
            ['#include "compute_kernel_api/eltwise_binary.h"', "void MAIN", "add_tiles_init(c0, c1);"],
            "add_init(",
        ),
    ],
)
def test_the_compute_kernel_is_spelled_for_its_tt_metal_version(new: bool, spelled: list[str], absent: str) -> None:
    row = next(r for r in tensix.harness_rows() if (r["op"], r["unit"]) == ("add", "FPU"))

    sut = tensix_harness.compute(row, new)

    assert all(text in sut for text in spelled), sut
    assert absent not in sut


def test_the_root_header_of_tt_metal_06_is_not_under_compute_kernel_api() -> None:
    assert tensix_harness.compute_include("compute_kernel_api.h", new=False) == "compute_kernel_api.h"
    assert tensix_harness.compute_include("eltwise_unary/exp.h", new=False) == "compute_kernel_api/eltwise_unary/exp.h"


@pytest.mark.tensix
def test_every_row_runs_correct_on_ttsim(tmp_path_factory: pytest.TempPathFactory) -> None:
    if shutil.which("docker") is None:
        pytest.fail("the tensix mark needs docker")
    library = tensix.ttsim(tmp_path_factory.mktemp("ttsim"))

    found = tensix.run_harness(library, tensix.IMAGE)

    if out := os.environ.get("ALLOY_TENSIX_VERDICTS"):  # the CI job uploads it: the record `verify` would write
        pathlib.Path(out).write_text(tensix.verdicts_text(found, library, tensix.IMAGE))
    assert len(found) == sum(len(tensix.row_dtypes(row)) for row in tensix.rows())
    assert all(v.ok for v in found), [v for v in found if not v.ok]


# ttsim runs the 0.8x spelling (test_every_row_runs_correct_on_ttsim); the card's 0.6x spelling is checked here.
@pytest.mark.parametrize(("new", "spelled"), [
    (False, ["mm_init(c0, c1, c16);", "matmul_tiles(c0, c1, 0, 0, 0, false);"]),
])  # fmt: skip
def test_the_card_matmul_kernel_accumulates_every_k_tile_into_one_dst_tile(new: bool, spelled: list[str]) -> None:
    row = next(r for r in tensix.harness_rows() if r["op"] == "mma")

    sut = tensix_harness.compute(row, new)

    assert all(text in sut for text in spelled), sut
    assert sut.count("pack_tile(0, c16)") == 1 and "for (uint32_t kt = 0; kt < num_tiles; ++kt)" in sut


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_the_reference_of_an_elementwise_row_takes_tiles_that_do_not_chain_as_a_product(op: str) -> None:
    import torch

    x, y = torch.full((64, 32), 6.0), torch.full((64, 32), 3.0)

    sut = tensix_harness.reference(op, [x, y])

    assert sut.shape == (64, 32)
    assert sut[0, 0].item() == {"add": 9.0, "sub": 3.0, "mul": 18.0, "div": 2.0}[op]


def test_the_reference_of_an_mma_row_is_the_matrix_product() -> None:
    import torch

    sut = tensix_harness.reference("mma", [torch.ones(32, 64), torch.ones(64, 32)])

    assert sut.shape == (32, 32) and sut[0, 0].item() == 64.0


@pytest.mark.parametrize(("row", "expected"), [
    ({"dtype": "bf16", "kind": "matmul"}, True),
    ({"dtype": "f32", "kind": "matmul"}, True),
    ({"dtype": "f32", "kind": "unary"}, True),
    ({"dtype": "bf16", "kind": "unary"}, False),
    ({"dtype": "bf16", "kind": "binary"}, False),
])  # fmt: skip
def test_a_matrix_product_accumulates_in_fp32_for_every_element_type_as_ask_tells_the_caller(
    row: dict[str, str], expected: bool
) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    assert tensix_harness.dest_fp32(row) is expected

    tile = Operand("tile_register", row["dtype"], (32, 32))
    answer = ask(Request("tensix", "mma", {"a": tile, "b": tile, "c": tile}), verify=False)
    assert isinstance(answer, Feasible), answer
    assert "fp32_dest_acc_en = true" in answer.setup["compute config"]


@pytest.mark.parametrize(("new", "spelled"), [
    (False, ['#include "compute_kernel_api/reduce.h"', "void MAIN"]),
])  # fmt: skip
def test_the_card_reduction_kernel_reduces_every_tile_into_one_dst_tile_against_one_scaler_tile(
    new: bool, spelled: list[str]
) -> None:
    row = next(r for r in tensix.harness_rows() if r["op"] == "reduce_add")

    sut = tensix_harness.compute(row, new)

    assert all(text in sut for text in spelled), sut
    assert "#define REDUCE_OP PoolType::SUM\n#define REDUCE_DIM ReduceDim::REDUCE_SCALAR" in sut
    assert sut.index("#define REDUCE_OP") < sut.index("reduce.h")  # 0.6x's template defaults name the macros
    assert sut.count("cb_wait_front(c1, 1)") == 1 and sut.count("pack_tile(0, c16)") == 1
    assert sut.index("reduce_tile<") < sut.index("pack_tile(0, c16)") < sut.index("reduce_uninit()")


@pytest.mark.parametrize("op", ["reduce_max", "reduce_max_row", "reduce_max_col"])
def test_a_max_reductions_largest_input_sits_where_a_partial_reduction_misses_it(op: str) -> None:
    import torch

    row = next(r for r in tensix.harness_rows() if r["op"] == op)
    data, _ = tensix_harness.inputs(row)
    at = int(torch.argmax(data).item())
    r = at // 32

    assert r < 32, "not in the last tile"
    assert r >= 16, "not in the first face of a tile"
    last_tile_only = data[32:].max().item()
    assert tensix_harness.reference("reduce_max", [data, torch.zeros(32, 32)]).item() > last_tile_only


@pytest.mark.parametrize(("op", "expected"), [("reduce_add", 2048.0), ("reduce_max", 1.0)])
def test_the_reference_of_a_reduction_is_one_value_over_every_tile(op: str, expected: float) -> None:
    import torch

    sut = tensix_harness.reference(op, [torch.ones(64, 32), torch.zeros(32, 32)])

    assert sut.numel() == 1 and sut.item() == expected


def test_the_reference_of_the_scan_runs_down_each_column_across_tiles() -> None:
    import torch

    sut = tensix_harness.reference("scan_add", [torch.ones(64, 32)])

    assert sut.shape == (64, 32)
    assert sut[31, 0].item() == 32.0 and sut[63, 5].item() == 64.0


@pytest.mark.parametrize("kind", ["reduction", "matmul"])
def test_a_reduction_accumulates_in_fp32_for_every_element_type_as_ask_tells_the_caller(kind: str) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    assert tensix_harness.dest_fp32({"dtype": "bf16", "kind": kind}) is True

    data = Operand("tile_register", "bf16", (64, 32))
    answer = ask(Request("tensix", "reduce_add", {"x": data}), verify=False)
    assert isinstance(answer, Feasible), answer
    assert "fp32_dest_acc_en = true" in answer.setup["compute config"] and "scaler" in answer.setup


@pytest.mark.parametrize(("op", "dim", "pool", "reduce_dim"), [
    ("reduce_add", "row", "SUM", "REDUCE_ROW"), ("reduce_max", "col", "MAX", "REDUCE_COL"),
    ("reduce_add", "all", "SUM", "REDUCE_SCALAR"),
])  # fmt: skip
def test_a_tensix_reduction_takes_its_dimension_from_dim(op: str, dim: str, pool: str, reduce_dim: str) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    answer = ask(Request("tensix", op, {"x": Operand("tile_register", "f32", (32, 32))}, dim=dim), verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.steps[0].spelling == f"reduce_init<PoolType::{pool}, ReduceDim::{reduce_dim}>(c0, c1, c16)"


@pytest.mark.parametrize(("target", "dim", "why"), [("tensix", "diag", "row, col, or all"),
                                                    ("avx2", "row", "Tensix reductions only")])  # fmt: skip
def test_a_dim_other_targets_or_dimensions_lack_is_invalid(target: str, dim: str, why: str) -> None:
    from alloy.isa.ask import Invalid, Operand, Request, Why, ask

    x = Operand("tile_register" if target == "tensix" else "vector", "f32", (32, 32) if target == "tensix" else (8,))
    answer = ask(Request(target, "reduce_add", {"x": x}, dim=dim), verify=False)

    assert isinstance(answer, Invalid) and answer.why is Why.FLAG and why in answer.reason, answer


def test_the_row_and_column_references_reduce_over_every_tile() -> None:
    import torch

    x = torch.arange(2 * 32 * 32, dtype=torch.float64).reshape(64, 32)  # two tiles, stacked down the rows

    row = tensix_harness.reference("reduce_add_row", [x])
    col = tensix_harness.reference("reduce_max_col", [x])

    assert torch.equal(row, x[:32].sum(1) + x[32:].sum(1)) and torch.equal(col, x[32:][-1])


@pytest.mark.parametrize(("op", "shape", "tiles"), [("reduce_add", (64, 64), 4), ("reduce_max", (64, 64), 4),
                                                     ("scan_add", (64, 32), 2)])  # fmt: skip
def test_a_reduction_or_scan_row_is_offered_checked_on_ttsim_with_one_init_and_one_call_per_tile(
    op: str, shape: tuple[int, int], tiles: int
) -> None:
    from alloy.isa.ask import Check, Feasible, Operand, Request, ask

    answer = ask(Request("tensix", op, {"x": Operand("tile_register", "f32", shape)}), verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.check == Check("run", "ttsim")
    assert (answer.steps[0].count, answer.steps[1].count) == (1, tiles)
    assert [s.spelling for s in answer.steps].count("pack_tile(0, c16)") == (op != "scan_add")


def test_a_scan_over_more_than_one_column_of_tiles_is_refused_with_one_column_as_nearest() -> None:
    """cumsum_tile's first flag restarts the total at the top of one column; the check covers one column."""
    from alloy.isa.ask import Infeasible, Operand, Request, Why, ask

    answer = ask(Request("tensix", "scan_add", {"x": Operand("tile_register", "f32", (64, 64))}), verify=False)

    assert isinstance(answer, Infeasible) and answer.why == Why.SHAPE
    assert answer.nearest == ("x tile_register:f32:64x32",)


def test_an_f32_tile_answer_carries_the_compute_config_its_check_ran_with_and_prefers_the_sfpu() -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    sfpu = ask(Request("tensix", "add", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)
    fpu = ask(Request("tensix", "add", {"x": Operand("tile_register", "f32", (32, 32))}, unit="fpu"), verify=False)

    assert isinstance(sfpu, Feasible) and sfpu.unit == "sfpu"
    assert (
        "fp32_dest_acc_en = true" in sfpu.setup["compute config"] and "UnpackToDestFp32" in sfpu.setup["compute config"]
    )
    assert isinstance(fpu, Feasible) and any("TF32" in note for note in fpu.notes)


def test_a_pending_row_is_offered_unverified_until_its_ttsim_run_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    from alloy.isa.ask import Feasible, Operand, Request, ask

    pending = tuple(dataclasses.replace(r, pending=True) if r.op == "scan_add" else r for r in tensix.rows())
    monkeypatch.setattr(tensix, "rows", lambda: pending)
    monkeypatch.setattr(tensix, "verdicts", dict)
    monkeypatch.setattr(tensix, "ttsim063_verdicts", dict)  # no run recorded with either tt-metal

    answer = ask(Request("tensix", "scan_add", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.check.status == "unverified" and "pending" in answer.check.basis


def test_a_tensix_minimum_is_refused_with_the_maximum_of_the_negation() -> None:
    from alloy.isa.ask import Infeasible, Operand, Request, Why, ask

    answer = ask(Request("tensix", "reduce_min", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.NO_ROW
    assert answer.nearest == ("tensix neg", "tensix reduce_max") and "negative_tile" in answer.fix


def test_the_log_lookup_gives_the_card_checked_sfpi_kernel_beside_the_tile_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["lookup", "tensix", "log", "f32"]) == 0

    printed = capsys.readouterr().out
    assert "log_tile<false>(0)" in printed and "0.012 to 0.0165" in printed
    assert "SFPU math kernel alloy_log_f32_sfpi" in printed and "tt-metal 0.63, Blackhole p150" in printed
    kernel = printed.split("SFPU math kernel alloy_log_f32_sfpi", 1)[1]  # the rung's text pastes in: no includes
    assert "sfpi_inline sfpi::vFloat alloy_log_f32(sfpi::vFloat x)" in kernel and "#include" not in kernel


@pytest.mark.parametrize("op", ["log", "exp"])
def test_ask_with_a_bound_answers_the_sfpi_kernel_with_its_card_verdict_and_full_source(op: str) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    answer = ask(Request("tensix", op, {"x": Operand("tile_register", "f32", (32, 32))}, max_ulp=8), verify=False)

    assert isinstance(answer, Feasible) and answer.unit == "sfpu"
    assert answer.check.status == "run" and answer.check.basis.startswith("card: tt-metal 0.63")
    assert f"inline void alloy_{op}_f32_face()" in answer.code and "#include" not in answer.code
    assert f"_llk_math_eltwise_unary_sfpu_params_<APPROX>(alloy_{op}_f32_face" in answer.steps[1].spelling
    assert any(note.startswith("dev: ") for note in answer.notes)


def test_ask_below_the_card_error_of_every_rung_is_refused_with_the_bound_that_holds() -> None:
    from alloy.isa.ask import Infeasible, Operand, Request, Why, ask
    from alloy.targets.tensix import isa as tensix

    best = tensix.rungs("log", "f32")[0].error_ulp
    request = Request("tensix", "log", {"x": Operand("tile_register", "f32", (32, 32))}, max_ulp=best / 2)

    answer = ask(request, verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.NO_RUNG
    assert answer.nearest == (f"max_ulp {best:.3g}",)


def test_a_tensix_answer_prints_every_include_its_checked_kernels_use_at_the_cards_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["lookup", "tensix", "sin", "f32"]) == 0

    printed = capsys.readouterr().out
    assert (
        'includes compute: #include "compute_kernel_api/common.h"' in printed
        and '#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"' in printed  # init_sfpu
        and 'reader/writer: #include "dataflow_api.h"' in printed
    )  # TensorAccessor at 0.6x, no tensor_accessor.h
    assert '"api/compute/' not in printed  # no tt-metal 0.8x spelling beside the card's
    assert '#include "compute_kernel_api/eltwise_unary/trigonometry.h"' in printed  # the row's own header


@pytest.mark.parametrize(("src", "dst", "op", "call"), [
    ("shared", "tile_register", "load", "copy_tile(cb, 0, dst)"),
    ("tile_register", "shared", "store", "pack_tile(dst, cb)"),
])  # fmt: skip
@pytest.mark.parametrize("dtype", ["f32", "bf16"])
def test_a_tile_between_a_cb_and_dst_moves_by_its_ttsim_checked_row(
    src: Space, dst: Space, op: str, call: str, dtype: str
) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    sut = ask(Request("tensix", "copy", {"src": Operand(src, dtype, (64, 32)), "dst": Operand(dst, dtype, (64, 32))}))

    assert isinstance(sut, Feasible), sut
    assert sut.steps[-1].spelling == call and sut.steps[-1].count == 2 and sut.check.status == "run"


def test_a_move_must_return_its_tile_bit_for_bit_and_a_transpose_must_move_every_off_diagonal_element() -> None:
    import torch

    move = next(r for r in tensix.harness_rows() if r["op"] == "load")
    x = tensix_harness.inputs(move)[0]
    swapped = tensix_harness.reference("transpose", [x])

    assert move["tol"] == 0.0
    assert torch.equal(tensix_harness.reference("load", [x]), x.double())
    assert (swapped != x.double()).sum().item() >= x.numel() - 2 * 32  # only the diagonals stay


def test_tilize_and_untilize_must_permute_the_faces_each_its_own_way() -> None:
    import torch

    row = next(r for r in tensix.harness_rows() if r["op"] == "tilize")
    x = tensix_harness.inputs(row)[0]
    tiled = tensix_harness.reference("tilize", [x])

    assert row["tol"] == 0.0
    assert torch.equal(tensix_harness.reference("untilize", [tiled.float()]), x.double())
    assert (tiled != x.double()).sum().item() > x.numel() // 2  # a plain copy fails
    assert (tiled != tensix_harness.reference("untilize", [x])).sum().item() > x.numel() // 2  # so does the other one


@pytest.mark.parametrize("op", ["tilize", "untilize"])
def test_a_layout_answer_inits_once_and_calls_once_per_tile(op: str) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    sut = ask(Request("tensix", op, {"x": Operand("tile_register", "bf16", (64, 32))}))

    assert isinstance(sut, Feasible), sut
    assert [s.count for s in sut.steps] == [1, 2] and sut.check.status == "run"


def test_transpose_is_a_tensix_op_only() -> None:
    from alloy.isa.ask import Feasible, Invalid, Operand, Request, ask

    assert isinstance(ask(Request("tensix", "transpose", {"x": Operand("tile_register", "bf16", (32, 32))})), Feasible)
    assert isinstance(ask(Request("avx2", "transpose", {"x": Operand("vector", "f32", (8,))})), Invalid)


def test_blackhole_063_lookup_and_ask_give_exact_headers_scaffolding_and_signatures(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from alloy.isa.ask import Feasible, Operand, Request, ask

    assert main(["lookup", "tensix", "transpose", "f32"]) == 0
    lookup_out = capsys.readouterr().out
    assert "header compute_kernel_api/transpose_wh.h" in lookup_out
    assert "header transpose.h" not in lookup_out and "api/compute/" not in lookup_out
    assert "namespace NAMESPACE { void MAIN" in lookup_out
    assert "void kernel_main()" in lookup_out and "never include tensor_accessor.h" in lookup_out

    sin_ans = ask(Request("tensix", "sin", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)
    assert isinstance(sin_ans, Feasible)
    assert '#include "compute_kernel_api/common.h"' in sin_ans.setup["header"]
    assert '#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"' in sin_ans.setup["header"]
    assert '#include "compute_kernel_api/eltwise_unary/trigonometry.h"' in sin_ans.setup["header"]
    assert "namespace NAMESPACE { void MAIN" in sin_ans.setup["scaffolding"]

    rung_ans = ask(Request("tensix", "log", {"x": Operand("tile_register", "f32", (32, 32))}, max_ulp=4), verify=False)
    assert isinstance(rung_ans, Feasible)
    assert '#include "compute_kernel_api/common.h"' in rung_ans.setup["header"]
    assert '#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"' in rung_ans.setup["header"]
    assert '#include "compute_kernel_api.h"' in rung_ans.setup["header"]
    assert "namespace NAMESPACE { void MAIN" in rung_ans.setup["scaffolding"]

    mma_ans = ask(
        Request(
            "tensix",
            "mma",
            {
                "a": Operand("tile_register", "f32", (64, 64)),
                "b": Operand("tile_register", "f32", (64, 64)),
                "c": Operand("tile_register", "f32", (64, 64)),
            },
        ),
        verify=False,
    )
    assert isinstance(mma_ans, Feasible)
    assert mma_ans.steps[0].spelling == "mm_init(c0, c1, c16)"
    assert mma_ans.steps[1].spelling == "matmul_tiles(c0, c1, 0, 0, 0, false)"
    assert "matmul_tiles(c0, c1, 0, 0, 0, false)" in mma_ans.code
    assert '#include "compute_kernel_api/matmul.h"' in mma_ans.setup["header"]
    assert "namespace NAMESPACE { void MAIN" in mma_ans.setup["scaffolding"]
    assert '#include "dataflow_api.h"' in mma_ans.setup["reader"]

    load_ans = ask(
        Request(
            "tensix",
            "copy",
            {"src": Operand("shared", "f32", (32, 32)), "dst": Operand("tile_register", "f32", (32, 32))},
        ),
        verify=False,
    )
    assert isinstance(load_ans, Feasible)
    assert load_ans.steps[0].spelling == "copy_tile_to_dst_init_short(cb)"
    assert "copy_init" not in load_ans.code
    assert "UnpackToDestFp32" in load_ans.setup["compute config"]

    # f32 through the unpacker is undefined on 0.63 (ttsim: tensix_unpacr unpack_to_dst=0): bf16 is the checked form
    tr_ans = ask(Request("tensix", "transpose", {"x": Operand("tile_register", "bf16", (32, 32))}), verify=False)
    assert isinstance(tr_ans, Feasible)
    assert tr_ans.steps[0].spelling == "transpose_wh_init(c0, c16)"
    assert tr_ans.steps[1].spelling == "transpose_wh_tile(c0, 0, 0)"
    assert '#include "compute_kernel_api/transpose_wh.h"' in tr_ans.setup["header"]

    noc_ans = ask(
        Request(
            "tensix", "copy", {"src": Operand("global", "f32", (32, 32)), "dst": Operand("shared", "f32", (32, 32))}
        ),
        verify=False,
    )
    assert isinstance(noc_ans, Feasible)
    assert '#include "dataflow_api.h"' in noc_ans.setup["header"]
    assert 'never #include "tensor_accessor.h"' in noc_ans.setup["header"]
    assert "void kernel_main()" in noc_ans.setup["scaffolding"]


def test_blackhole_063_reduction_select_log_and_comparison_traps(capsys: pytest.CaptureFixture[str]) -> None:
    from alloy.isa.ask import Feasible, Infeasible, Operand, Request, ask

    red = ask(Request("tensix", "reduce_add", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)
    assert isinstance(red, Feasible)
    scaffolding = red.setup["scaffolding"]
    assert '#define REDUCE_OP ...; #define REDUCE_DIM ... before #include "compute_kernel_api/reduce.h"' in scaffolding
    assert scaffolding.index("#define REDUCE_OP") < scaffolding.index("namespace NAMESPACE")
    assert "compute_kernel_hw_startup(c0, c1, c16); reduce_init<...>(c0, c1, c16)" in scaffolding

    tr32 = ask(Request("tensix", "transpose", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)
    assert isinstance(tr32, Infeasible) and "UndefinedBehavior: tensix_unpacr" in tr32.reason
    tr = ask(Request("tensix", "transpose", {"x": Operand("tile_register", "bf16", (32, 32))}), verify=False)
    assert isinstance(tr, Feasible)
    assert "transpose_wh_init(c0, c16)" in tr.setup["scaffolding"]

    sel = ask(Request("tensix", "select", {"x": Operand("tile_register", "f32", (32, 32))}), verify=False)
    assert isinstance(sel, Feasible)
    assert sel.steps[1].spelling == "where_fp32_tile(0, 1, 2, 0)"
    assert "where_fp32_tile(0, 1, 2, 0)" in sel.code and "DataFormat::Float32" not in sel.code
    select_row = next(r for r in tensix.harness_rows() if r["op"] == "select")
    assert "where_fp32_tile(0, 1, 2, 0);" in tensix_harness.compute(select_row, new=False)
    assert "where_tile<DataFormat::Float32>(0, 1, 2, 0);" in tensix_harness.compute(select_row, new=True)

    assert main(["lookup", "tensix", "select", "f32"]) == 0
    sel_out = capsys.readouterr().out
    assert "call: where_fp32_tile(0, 1, 2, 0)" in sel_out and "the [v08] spelling only" in sel_out

    for op in ("log", "abs", "tanh"):
        assert main(["lookup", "tensix", op, "f32"]) == 0
        out = capsys.readouterr().out
        assert "header compute_kernel_api.h" in out
        assert f"no compute_kernel_api/eltwise_unary/{op}.h" in out

    for cmp_op in ("lt", "gt", "le", "ge"):
        assert main(["lookup", "tensix", cmp_op, "f32"]) == 0
        out = capsys.readouterr().out
        assert f"tt-metal 0.63 has no {cmp_op}_binary_tile" in out


def test_every_tensix_v06_header_and_card_function_exists_in_pinned_tt_metal_063_headers() -> None:
    import json
    import re

    from alloy.hb_plugin.pages import MANIFEST, SKILLS

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    v063_headers = {
        path.removeprefix("tt_metal/include/")
        for path in manifest["packets"]["tensix"]["pages"]["tt-metal-compute-api"]["sources"]
    }
    compute_api = (SKILLS / "tt-metal-compute-api" / "SKILL.md").read_text(encoding="utf-8")
    dataflow_api = (SKILLS / "tt-metal-dataflow-api" / "SKILL.md").read_text(encoding="utf-8")

    for row in tensix.rows():
        if row.unit == "noc":  # a dataflow call, not a compute one: declared in the 0.63 dataflow API
            fn_name = tensix.card_spelled(row, "call").split("(")[0].strip()
            assert re.search(rf"\b(?:inline|FORCE_INLINE)\s+void\s+{re.escape(fn_name)}\s*\(", dataflow_api), row.op
            continue
        headers = tensix_harness.compute_headers({"op": row.op, "kind": row.kind, "header": row.header}, False)
        assert all(header in v063_headers for header in headers), (row.op, headers)
        for field in ("init", "call"):
            spelling = tensix.card_spelled(row, field)
            fn_name = spelling.split("(")[0].split("<")[0].strip()
            assert re.search(rf"\bALWI\s+void\s+{re.escape(fn_name)}\s*\(", compute_api), (row.op, field, spelling)


def test_the_fidelity_alloy_answers_keeps_every_fpu_row_within_its_bound_on_ttsim() -> None:
    """Each FPU row's chosen math fidelity holds its tolerance bound on ttsim, while lower fidelities (LoFi on
    products, and HiFi2 on f32 matmul and mul) exceed the bound."""
    fpu = [(r, d) for r in tensix.rows() if r.unit == "FPU" for d in tensix.row_dtypes(r)]

    chosen = {(r.op, d): tensix.fidelity(r, d) for r, d in fpu}

    assert chosen[("mma", "f32")] == "HiFi3" and chosen[("mul", "f32")] == "HiFi3"
    assert chosen[("mma", "bf16")] == "HiFi2" and chosen[("reduce_add", "f32")] == "HiFi2"
    for row, dtype in fpu:
        errors = tensix.fidelity_errors(row.op, dtype)
        assert errors[chosen[(row.op, dtype)]] <= tensix.tolerance(row, dtype), (row.op, dtype, errors)
    products = [(r, d) for r, d in fpu if r.op in ("mul", "mma")]
    assert [tensix.fidelity_errors(r.op, d)["LoFi"] > tensix.tolerance(r, d) for r, d in products] == [True] * 4
    raised = [(r, d) for r, d in fpu if chosen[(r.op, d)] == "HiFi3"]
    assert [tensix.fidelity_errors(r.op, d)["HiFi2"] > tensix.tolerance(r, d) for r, d in raised] == [True, True]


def test_a_tensix_answer_names_its_fidelity_and_an_fpu_answer_the_error_at_each(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["lookup", "tensix", "mma", "f32"])
    main(["lookup", "tensix", "exp", "bf16"])

    out = capsys.readouterr().out
    assert "math_fidelity HiFi3; max rel error on ttsim with tt-metal 0.63: LoFi 0.42, HiFi2 0.011" in out
    assert "    math_fidelity HiFi2\n" in out


def test_the_harness_runs_each_row_at_the_fidelity_alloy_answers() -> None:
    sut = {(r["op"], r["dtype"], r["unit"]): r["fidelity"] for r in tensix.harness_rows()}

    assert sut[("mul", "f32", "FPU")] == "HiFi3" and sut[("mul", "f32", "SFPU")] == "HiFi2"
    assert set(sut.values()) == {"HiFi2", "HiFi3"}


def test_a_tensix_lookup_spelled_bfloat16_answers_as_bf16(capsys: pytest.CaptureFixture[str]) -> None:
    """``lookup tensix matmul_tiles bfloat16`` normalizes ``bfloat16`` to ``bf16``."""
    code = main(["lookup", "tensix", "matmul_tiles", "bfloat16"])

    out = capsys.readouterr().out
    assert code == 0 and "tensix/bf16/mma" in out


def test_the_tensix_note_names_the_source_format_switch_before_copying_an_f32_tile(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A bf16 matmul lookup documents switching the unpacker source format before copying an f32 tile to DST."""
    main(["lookup", "tensix", "matmul_tiles", "bf16"])

    assert "copy_tile_to_dst_init_short_with_dt(cb_bf16, cb_f32)" in capsys.readouterr().out


def test_a_hip_matrix_lookup_states_the_tile_contract_before_the_tile(capsys: pytest.CaptureFixture[str]) -> None:
    """A HIP matrix lookup states the B layout (K x N row-major) and C/D element type contract."""
    main(["lookup", "hip", "mma", "f16"])

    out = capsys.readouterr().out
    assert "B given as K x N row-major" in out and "C and D as f16" in out


@pytest.mark.parametrize("op, dtype", [("load", "f32"), ("mma", "bf16")])
def test_a_mixed_format_gemm_lookup_names_the_srca_switch_and_the_matmul_reinit(
    op: str, dtype: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Mixed-format GEMM lookups document switching srcA format before copying f32 C to DST and reinitializing matmul
    afterward."""
    main(["lookup", "tensix", op, dtype])

    out = capsys.readouterr().out
    assert "copy_tile_to_dst_init_short_with_dt(cb_bf16, cb_f32)" in out
    assert "mm_init_short_with_dt(cb_a, cb_bf16, cb_f32)" in out


@pytest.mark.parametrize("op", ["exp", "log"])
def test_an_f32_tensix_math_ask_without_a_bound_answers_with_the_sfpi_rung(
    op: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An f32 ``exp`` or ``log`` ask without a bound answers with the SFPI rung rather than the lower-accuracy stock
    tile call."""
    code = main(["ask", "tensix", op, "--x", "tile_register:f32:32x32"])

    out = capsys.readouterr().out
    assert code == 0 and f"alloy_{op}_f32_sfpi" in out and f"alloy_{op}_f32_face" in out
    assert "ttsim v1.9.6" in out and ("fast option: the tile call exp_tile" in out) == (op == "exp")


def test_a_loose_bound_still_gets_the_stock_exp_tile(capsys: pytest.CaptureFixture[str]) -> None:
    main(["ask", "tensix", "exp", "--x", "tile_register:f32:32x32", "--max-ulp", "30000"])

    assert "exp_tile(0)" in capsys.readouterr().out


@pytest.mark.parametrize(("y", "multiply"), [("tile_register:f32:32x32", "mul_binary_tile(0, 1, 0)"),
                                             ("0.68", "mul_unary_tile(0,")])  # fmt: skip
def test_tensix_pow_is_feasible_as_exp_of_y_log_x(y: str, multiply: str, capsys: pytest.CaptureFixture[str]) -> None:
    """``ask tensix pow`` accepts both tile and scalar ``--y`` operands and composes ``exp(y * log(x))``."""
    code = main(["ask", "tensix", "pow", "--x", "tile_register:f32:32x32", "--y", y])

    out = capsys.readouterr().out
    assert code == 0 and "tensix pow: feasible" in out and multiply in out
    assert "alloy_log_f32_face" in out and "alloy_exp_f32_face" in out


@pytest.mark.parametrize(("dim", "strip"), [("row", (32, 64)), ("col", (64, 32))])
def test_a_reduction_per_row_or_column_takes_one_strip_of_tiles(dim: str, strip: tuple[int, int]) -> None:
    """Reproducer (never remove): a reduction per row of a 64x64 operand mixed row r with row r + 32."""
    from alloy.isa.ask import Feasible, Infeasible, Operand, Request, Why, ask

    square, one = ({"x": Operand("tile_register", "f32", shape)} for shape in ((64, 64), strip))

    refused = ask(Request("tensix", "reduce_add", square, dim=dim), verify=False)
    answer = ask(Request("tensix", "reduce_add", one, dim=dim), verify=False)

    assert isinstance(refused, Infeasible) and refused.why is Why.SHAPE, refused
    assert refused.nearest == (f"x tile_register:f32:{strip[0]}x{strip[1]}",)
    assert isinstance(answer, Feasible) and answer.steps[1].count == 2, answer


def test_a_tile_call_refuses_a_column_major_operand() -> None:
    """Reproducer (never remove): a tile call on a row-major and a column-major operand paired wrong elements."""
    from alloy.isa.ask import Infeasible, Operand, Request, Why, ask

    operands = {"a": Operand("tile_register", "f32", (64, 64)),
                "b": Operand("tile_register", "f32", (64, 64), "col_major")}  # fmt: skip

    answer = ask(Request("tensix", "add", operands), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.LAYOUT, answer


def test_pow_checks_its_tiles_and_counts_them() -> None:
    """Reproducer (never remove): pow took any shape, answered one tile for all, and did not need x."""
    from alloy.isa.ask import Feasible, Infeasible, Invalid, Operand, Request, Why, ask

    def tile(*shape: int) -> Operand:
        return Operand("tile_register", "f32", shape)

    whole = ask(Request("tensix", "pow", {"x": tile(64, 64), "y": tile(64, 64)}), verify=False)
    partial = ask(Request("tensix", "pow", {"x": tile(48, 48), "y": Operand("register", "f32", (1,))}), verify=False)
    unequal = ask(Request("tensix", "pow", {"x": tile(64, 64), "y": tile(32, 32)}), verify=False)
    baseless = ask(Request("tensix", "pow", {"y": tile(32, 32)}), verify=False)

    assert isinstance(whole, Feasible) and {step.count for step in whole.steps} == {4}, whole
    assert isinstance(partial, Infeasible) and partial.why is Why.SHAPE, partial
    assert isinstance(unequal, Invalid) and unequal.why is Why.CHAIN, unequal
    assert isinstance(baseless, Invalid) and baseless.why is Why.OPERANDS, baseless


def test_a_product_into_another_type_than_its_inputs_is_refused() -> None:
    """Reproducer (never remove): an f32 product into a bf16 c carried the check of the f32 product."""
    from alloy.isa.ask import Infeasible, Operand, Request, Why, ask

    tile, half = (Operand("tile_register", dtype, (32, 32)) for dtype in ("f32", "bf16"))

    answer = ask(Request("tensix", "mma", {"a": tile, "b": tile, "c": half}), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.ELEMENT_TYPE, answer
