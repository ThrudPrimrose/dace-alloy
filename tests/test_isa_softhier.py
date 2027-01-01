# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SoftHier v1 rows: each one recorded as run on GVSoC, the planted wrong rows recorded as failed, the lookup
answering from those records with code that builds alone, and the programs the harness runs."""

import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest

from alloy.isa.__main__ import main
from alloy.isa.ask import Check, Completion, Feasible, Infeasible, Invalid, Operand, Request, Why, ask
from alloy.isa.mathkernels import kernel as math_kernel
from alloy.isa.validate import RISCV_CC, RVV_FLAGS
from alloy.jsontype import Json
from alloy.targets.softhier import harness as softhier_harness
from alloy.targets.softhier import isa as softhier


def shared(dtype: str, *shape: int) -> Operand:
    return Operand("shared", dtype, shape)


def test_every_row_at_every_dtype_has_a_passing_gvsoc_run_of_its_current_code() -> None:
    verdicts = softhier.verdicts()

    for row in softhier.rows():
        for dtype in row.dtypes:
            verdict = softhier.verdict_of(row, dtype)
            assert verdict is not None, (row.key(), dtype)
            assert verdict.ok, (row.key(), dtype, verdict.error)
    assert len(verdicts) == len(softhier.harness_rows(with_planted=False))
    assert {key: softhier.recorded()[key] for key in softhier.pins()} == softhier.pins()


def test_every_planted_wrong_row_was_run_and_failed_its_check() -> None:
    """The checks can fail: a vfsub spelled as add, and a 2D copy with swapped strides, both fail verification."""
    planted = softhier.recorded()["planted"]

    current = {(r.key(), d): softhier.digest(r, d) for r in softhier.planted() for d in r.dtypes}

    assert {
        (p["name"], p["dtype"]): p["digest"] for p in planted
    } == current  # the record ran the planted code as it is
    assert all(p["ok"] is False and p["error"] for p in planted), planted


def test_a_record_of_a_row_changed_since_its_run_is_stale_and_left_out(tmp_path: pathlib.Path) -> None:
    add = next(r for r in softhier.rows() if r.op == "add")
    current = softhier.Verdict("add", "f32", ok=True, rel=0.0, digest=softhier.digest(add, "f32"))
    changed = softhier.Verdict("add", "f16", ok=True, rel=0.0, digest="0123456789abcdef")
    path = tmp_path / "verified.toml"
    path.write_text(softhier.verdicts_text([current, changed], [], "2026-11-18"))

    sut = softhier.verdicts(path)

    assert sut == {("add", "f32"): current}


def test_every_download_of_the_stack_is_pinned_by_commit_or_digest() -> None:
    """Nothing the build fetches floats: every source has a commit, every archive and uv a sha256."""
    import tomllib

    pins = tomllib.loads(softhier.PINS_PATH.read_text())
    sources = [pins[name] for name in ("gvsoc", "sdk", "toolchain", "systemc", "dramsys")] + pins["dramsys"]["fetch"]

    assert all(len(s.get("commit", "")) == 40 or len(s.get("sha256", "")) == 64 for s in sources), sources
    assert len(pins["python"]["uv_sha256"]) == 64 and pins["python"]["version"].count(".") == 2
    assert "@sha256:" in pins["base"]["image"]
    assert softhier.pins()["pins"].startswith("sha256:")


def test_a_record_made_on_other_pins_is_stale(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add = next(r for r in softhier.rows() if r.op == "add")
    current = softhier.Verdict("add", "f32", ok=True, rel=0.0, digest=softhier.digest(add, "f32"))
    path = tmp_path / "verified.toml"
    path.write_text(softhier.verdicts_text([current], [], "2026-11-18"))
    moved = softhier.pins() | {"sdk": "https://github.com/pulp-platform/softhier-sdk.git 0000000"}

    assert softhier.verdicts(path) == {("add", "f32"): current}
    monkeypatch.setattr(softhier, "pins", lambda: moved)
    assert softhier.verdicts(path) == {}


def test_a_changed_wait_or_harness_changes_the_digest_of_the_row_whose_program_runs_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = softhier.rows()
    copy_1d = next(r for r in rows if r.key() == "copy_1d")
    before = softhier.digest(copy_1d, "bytes")
    changed = tuple(dataclasses.replace(r, code=r.code + "// changed\n") if r.key() == "wait_idma" else r for r in rows)
    monkeypatch.setattr(softhier, "rows", lambda: changed)
    after_wait = softhier.digest(copy_1d, "bytes")
    monkeypatch.setattr(softhier, "rows", lambda: rows)
    monkeypatch.setattr(softhier, "HARNESS", pathlib.Path(__file__))

    assert len({before, after_wait, softhier.digest(copy_1d, "bytes")}) == 3


def test_an_image_is_hashed_in_chunks_not_read_whole(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    image = tmp_path / "softhier-v1.sif"
    image.write_bytes(b"sif" * 100_000)
    expected = "sha256:" + hashlib.sha256(image.read_bytes()).hexdigest()

    def whole(path: pathlib.Path) -> bytes:
        raise AssertionError(f"read whole: {path}")

    monkeypatch.setattr(pathlib.Path, "read_bytes", whole)

    assert softhier.image_digest(image) == expected


def test_a_wait_row_is_checked_by_the_program_of_the_row_that_issues_its_work() -> None:
    waits = [r for r in softhier.rows() if r.op == "wait"]

    assert {r.key() for r in waits} == {"wait_idma", "wait_redmule"}
    for wait in waits:
        issuer = next(r for r in softhier.rows() if r.key() == wait.checked_by)
        body = "\n".join(line for line in wait.code.strip().splitlines() if not line.startswith("#include"))
        assert body in issuer.code, wait.key()
    assert not {r["name"] for r in softhier.harness_rows()} & {w.key() for w in waits}


def test_each_planted_row_changes_exactly_one_call_of_a_real_row() -> None:
    by_key = {r.key(): r for r in softhier.rows()}

    for name, (real, right, wrong) in softhier.PLANTED.items():
        sut = next(r for r in softhier.planted() if r.key() == name)
        assert by_key[real].code.count(right) == 1
        assert sut.code == by_key[real].code.replace(right, wrong) and sut.kind == by_key[real].kind


def test_the_architecture_file_holds_every_configuration_value_as_the_sdk_config_script_reads_it() -> None:
    sut = softhier.arch()

    found = dict(re.findall(r"^\s*self\.(\w+)\s*=\s*(.+)$", sut, re.MULTILINE))
    assert set(found) == set(softhier.config())
    assert found["num_cluster_x"] == "2" and found["hbm_chan_placement"] == "[2, 0, 0, 2]"
    assert int(found["cluster_tcdm_size"], 16) == 1 << 20


def test_vlmax_at_lmul_8_is_vlen_times_8_over_the_element_bits() -> None:
    assert softhier.vlmax("f32") == 64 and softhier.vlmax("f16") == 128


@pytest.mark.parametrize("dtype", ["f32", "f16"])
def test_a_vector_answer_strip_mines_with_vsetvl_and_answers_the_tail_without_a_mask(dtype: str) -> None:
    answer = ask(Request("softhier", "add", {"x": shared(dtype, 300), "y": shared(dtype, 300)}), verify=False)

    assert isinstance(answer, Feasible), answer
    lanes = softhier.vlmax(dtype)
    strips = -(-300 // lanes)
    assert answer.unit == "spatz"
    assert answer.steps[0].spelling == f"__riscv_vsetvl_e{dtype[1:]}m8(n - i)" and answer.steps[0].count == strips
    assert f"__riscv_vfadd_vv_{dtype}m8" in answer.steps[1].spelling
    assert any(f"{300 - (strips - 1) * lanes} elements, is the tail" in note for note in answer.notes)


def test_an_answer_includes_only_toolchain_and_sdk_headers_that_its_setup_names() -> None:
    """The code compiles alone with the build line: no Alloy header it does not show."""
    requests = [Request("softhier", "fma", {"x": shared("f16", 64)}),
                Request("softhier", "copy", {"src": Operand("global", "f32", (64, 64)), "dst": shared("f32", 32, 64)}),
                Request("softhier", "mma", {"a": shared("f16", 32, 64), "b": shared("f16", 64, 32),
                                            "c": shared("f16", 32, 32)})]  # fmt: skip

    for request in requests:
        answer = ask(request, verify=False)
        assert isinstance(answer, Feasible), answer
        includes = re.findall(r'#include [<"]([^>"]+)[>"]', answer.code)
        assert includes and all(h == "riscv_vector.h" or h.startswith("flex_") for h in includes), includes
        assert answer.setup["build"] == softhier.build_line() and "-c alloy.c" in answer.setup["build"]
        assert "config.py alloy_v1.py --output-dir $SOFTHIER_SDK/runtime/runtime/include" in answer.setup["arch"]
        assert answer.setup["run"].startswith("SOFTHIER_ARCH_FILE=alloy_v1.py gvsoc --target=")


def test_the_v1_header_replaces_the_sdks_own_because_the_sdk_headers_include_it_beside_themselves() -> None:
    """A -I folder ahead of the SDK's does not win over a quoted include, so the generated header replaces the SDK's
    own."""
    assert softhier.ARCH_HEADER.endswith("--output-dir $SOFTHIER_SDK/runtime/runtime/include")
    for line in (softhier.build_line(), softhier.link_line()):
        assert re.findall(r"-I (\S+)", line) == ["$SOFTHIER_SDK/runtime/runtime/include"]


def test_a_copy_of_a_block_of_hbm_into_tcdm_is_a_2d_idma_copy_that_completes_on_its_wait() -> None:
    request = Request("softhier", "copy", {"src": Operand("global", "f32", (64, 256)), "dst": shared("f32", 32, 16)})

    answer = ask(request, verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.unit == "idma" and answer.completion == Completion("idma", "wait on=idma")
    call = answer.steps[0].spelling
    assert call.startswith("alloy_copy_2d(local(offset), hbm_west(node, offset) + (row0 * 256 + col0) * 4,")
    assert call.endswith(", 64, 64, 1024, 32)")  # row bytes, dst stride (packed), src stride (the matrix row), rows


def test_a_store_of_a_tcdm_block_into_an_hbm_matrix_strides_the_destination() -> None:
    request = Request("softhier", "copy", {"src": shared("f16", 8, 32), "dst": Operand("global", "f16", (128, 128))})

    answer = ask(request, verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.steps[0].spelling.endswith(", 64, 256, 64, 8)")


def test_a_contiguous_copy_is_one_1d_transfer_of_its_bytes() -> None:
    request = Request("softhier", "copy", {"src": shared("f32", 300), "dst": Operand("global", "f32", (300,))})

    answer = ask(request, verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.steps[0].spelling == "alloy_copy_1d(hbm_west(node, offset), local(offset), 1200)"


def test_a_copy_between_two_tcdm_tiles_is_not_covered_by_the_checked_rows() -> None:
    request = Request("softhier", "copy", {"src": shared("f32", 64), "dst": shared("f32", 64)})

    answer = ask(request, verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.SPACE


def test_an_mma_runs_on_redmule_with_its_extents_in_redmule_order_and_completes_on_its_wait() -> None:
    request = Request("softhier", "mma", {"a": shared("f16", 24, 40), "b": shared("f16", 40, 72),
                                          "c": shared("f16", 24, 72)})  # fmt: skip

    answer = ask(request, verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.unit == "redmule" and answer.completion == Completion("redmule", "wait on=redmule")
    assert answer.steps[0].spelling == "flex_redmule_config(24, 40, 72)"
    assert "flex_redmule_config(m, k, n);" in answer.code


def test_an_f32_mma_is_refused_with_the_f16_product_of_the_same_shape() -> None:
    request = Request("softhier", "mma", {"a": shared("f32", 32, 32), "b": shared("f32", 32, 32),
                                          "c": shared("f32", 32, 32)})  # fmt: skip

    answer = ask(request, verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.ELEMENT_TYPE
    assert answer.nearest == ("a shared:f16:32x32, b shared:f16:32x32, c shared:f16:32x32",)


def test_vector_data_in_hbm_is_refused_with_the_idma_copy_into_tcdm_as_the_fix() -> None:
    answer = ask(Request("softhier", "mul", {"x": Operand("global", "f32", (512,))}), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.SPACE
    assert answer.nearest == ("x shared:f32:512",) and "ask softhier copy" in answer.fix


@pytest.mark.parametrize(("on", "call"), [("idma", "flex_dma_async_wait_all()"), ("redmule", "flex_redmule_wait()")])
def test_each_completion_token_has_a_wait_and_softhier_needs_no_fence(on: str, call: str) -> None:
    wait = ask(Request("softhier", "wait", on=on), verify=False)
    fence = ask(Request("softhier", "fence", kind="proxy"), verify=False)

    assert isinstance(wait, Feasible) and [s.spelling for s in wait.steps] == [call]  # the engine only, no barrier
    assert any("barrier kind=cluster" in note for note in wait.notes)
    assert isinstance(fence, Infeasible) and fence.why is Why.NO_ROW and "wait on=idma" in fence.nearest


def test_a_barrier_names_its_scope() -> None:
    cluster = ask(Request("softhier", "barrier", kind="cluster"), verify=False)
    nameless = ask(Request("softhier", "barrier"), verify=False)

    assert isinstance(cluster, Feasible) and cluster.steps[0].spelling == "flex_intra_cluster_sync()"
    assert isinstance(nameless, Invalid) and nameless.expected == ("barrier kind=cluster", "barrier kind=global")


def test_a_double_buffered_copy_and_mma_list_is_refused_without_the_waits_it_needs() -> None:
    from alloy.isa.ask import Combined, ask_all

    copy = Request("softhier", "copy", {"src": Operand("global", "f16", (64, 64)), "dst": shared("f16", 64, 64)})
    mma = Request(
        "softhier", "mma", {"a": shared("f16", 64, 64), "b": shared("f16", 64, 64), "c": shared("f16", 64, 64)}
    )
    store = Request("softhier", "copy", {"src": shared("f16", 64, 64), "dst": Operand("global", "f16", (64, 64))})
    wait_idma = Request("softhier", "wait", on="idma")
    wait_redmule = Request("softhier", "wait", on="redmule")

    missing = ask_all([copy, mma, wait_redmule], verify=False)
    early_mma = ask_all([copy, mma, wait_idma, wait_redmule], verify=False)
    early_store = ask_all([copy, wait_idma, mma, store, wait_redmule, wait_idma], verify=False)
    ordered = ask_all([copy, wait_idma, mma, wait_redmule, store, wait_idma], verify=False)

    assert isinstance(missing, Infeasible) and missing.why is Why.ORDER and "wait on=idma" in missing.reason
    assert (
        isinstance(early_mma, Infeasible) and early_mma.why is Why.ORDER and "before `wait on=idma`" in early_mma.reason
    )
    assert (
        isinstance(early_store, Infeasible)
        and early_store.why is Why.ORDER
        and "before `wait on=redmule`" in early_store.reason
    )
    assert isinstance(ordered, Combined), ordered


def test_a_failed_record_refuses_the_row_and_a_missing_one_leaves_it_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add = next(r for r in softhier.rows() if r.op == "add")
    request = Request("softhier", "add", {"x": shared("f32", 64)})
    monkeypatch.setattr(softhier, "verdict_of", lambda row, dtype: None)
    missing = ask(request, verify=False)
    failed = softhier.Verdict("add", "f32", ok=False, rel=1.0, error="max error 1 over max |reference| > 1e-06")
    monkeypatch.setattr(softhier, "verdict_of", lambda row, dtype: failed if row == add else None)

    refused = ask(request, verify=False)

    assert isinstance(missing, Feasible) and missing.check.status == "unverified"
    assert isinstance(refused, Infeasible) and refused.why is Why.CHECK_FAILED and "1e-06" in refused.reason


def test_a_recorded_run_is_the_answers_check(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = softhier.Verdict("reduce_add", "f32", ok=True, rel=3e-7)
    monkeypatch.setattr(softhier, "verdict_of", lambda row, dtype: ran)

    answer = ask(Request("softhier", "reduce_add", {"x": shared("f32", 300)}), verify=False)

    assert isinstance(answer, Feasible)
    assert answer.check == Check("run", f"GVSoC {softhier.TARGET}, SoftHier v1, max rel error 3e-07")


def test_the_lookup_prints_a_rows_code_and_build_line_and_refuses_an_element_type_without_a_row(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["lookup", "softhier", "reduce_max", "f16"]) == 0
    printed = capsys.readouterr().out
    assert f"verified on GVSoC {softhier.TARGET}" in printed
    assert "_Float16 alloy_reduce_max_f16(const _Float16* x, size_t n)" in printed
    assert f"build: {softhier.build_line()}" in printed

    assert main(["lookup", "softhier", "add", "f64"]) == 2
    assert "the add rows are f16, f32" in capsys.readouterr().err


@pytest.mark.parametrize(("op", "dtype", "taken"), [("mma", "f32", "f16"), ("wait", "f32", None)])
def test_only_a_row_of_untyped_data_answers_any_element_type(op: str, dtype: str, taken: str | None,
                                                          capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    """RedMulE multiplies f16: an f32 lookup is refused with the type it takes; a wait moves no data."""
    code = main(["lookup", "softhier", op, dtype])

    if taken is None:
        assert code == 0 and "wait_idma on idma" in capsys.readouterr().out
    else:
        assert code == 2 and f"the {op} rows are {taken}" in capsys.readouterr().err


def test_the_harness_program_runs_the_rows_code_verbatim_inside_the_sdk_frame() -> None:
    for row in softhier.harness_rows():
        source, _ = softhier_harness.program(row)
        assert row["code"].strip() in source, row["name"]
        assert source.index("flex_barrier_xy_init();") < source.index("flex_eoc(0);")
        if row["kind"] in ("binary", "fma", "move", "reduction", "sync_cluster", "barrier_global"):
            assert f"{row['fn']}(" in source.split("int main()")[1], row["name"]


def test_the_copy_checks_move_distinct_words_so_a_reordered_copy_fails() -> None:
    for row in softhier.harness_rows():
        if row["kind"] in ("dma_1d", "dma_2d"):
            _, expected = softhier_harness.program(row)
            moved = (
                expected
                if row["kind"] == "dma_1d"
                else expected[: softhier_harness.BLOCK[0] * softhier_harness.BLOCK[1]]
            )
            assert len(set(moved)) == len(moved), row["name"]


def test_the_2d_check_gathers_the_block_and_scatters_it_back_into_zeros() -> None:
    row = next(r for r in softhier.harness_rows() if r["name"] == "copy_2d")

    source, expected = softhier_harness.program(row)

    rows, cols = softhier_harness.BLOCK
    block, scattered = expected[: rows * cols], expected[rows * cols :]
    assert len(scattered) == softhier_harness.ROWS * softhier_harness.COLS
    assert sum(1 for w in scattered if w) <= rows * cols and set(block) <= set(scattered)
    assert source.count("alloy_copy_2d(") == 2 + 1  # the definition and two calls


def test_the_reference_of_the_product_accumulates_a_times_b_into_c() -> None:
    row = next(r for r in softhier.harness_rows() if r["name"] == "mma")
    m, n, k = softhier_harness.MMA

    sut = softhier_harness.reference(row)

    a, b, c = (softhier_harness.draw("mma", "f16", count, seed) for seed, count in enumerate((m * k, k * n, m * n)))
    assert len(sut) == m * n
    assert sut[n + 1] == pytest.approx(c[n + 1] + sum(a[k + p] * b[p * n + 1] for p in range(k)))


def test_a_result_off_by_one_f32_ulp_passes_the_add_bound_and_one_off_by_a_thousandth_does_not() -> None:
    row = next(r for r in softhier.harness_rows() if (r["name"], r["dtype"]) == ("add", "f32"))
    want = softhier_harness.reference(row)
    exact = [softhier_harness.bits(x, "f32") for x in want]
    nudged = [*exact[:-1], exact[-1] + 1]
    wrong = [*exact[:-1], softhier_harness.bits(want[-1] + 0.001 * max(map(abs, want)), "f32")]

    assert softhier_harness.compare(row, nudged, [])[0] is True
    assert softhier_harness.compare(row, wrong, [])[0] is False


@pytest.mark.softhier
def test_every_row_runs_correct_on_gvsoc_and_every_planted_row_fails() -> None:
    """In the SoftHier v1 image (SOFTHIER_IMAGE, helpers/build_softhier_image.sh), or on a GVSoC installed here."""
    image = os.environ.get("SOFTHIER_IMAGE")
    if image and shutil.which("singularity") is None:
        pytest.fail("SOFTHIER_IMAGE is set but singularity is not on PATH")

    found, wrong = softhier.parsed(softhier.run_harness(image=pathlib.Path(image) if image else None))

    assert len(found) == len(softhier.harness_rows(with_planted=False))
    assert all(v.ok for v in found), [dataclasses.asdict(v) for v in found if not v.ok]
    assert wrong and not any(v.ok for v in wrong), wrong


def vector_row(op: str, dtype: str) -> Json:
    return next(r for r in softhier.harness_rows() if (r["name"], r["dtype"]) == (op, dtype))


def words_of(values: list[float], dtype: str) -> list[int]:
    return [softhier_harness.bits(softhier_harness.rounded(x, dtype), dtype) for x in values]


@pytest.mark.parametrize("dtype", ["f32", "f16"])
def test_a_reduction_that_drops_the_tail_strip_or_five_terms_fails_its_check(dtype: str) -> None:
    """The tail strip holds the largest terms: a sum or maximum without it, or a sum short of five terms, is caught."""
    xs = softhier_harness.vector_inputs("reduce_add", dtype, 1)[0]
    tail = softhier_harness.TAIL
    total, maximum = vector_row("reduce_add", dtype), vector_row("reduce_max", dtype)

    assert softhier_harness.compare(total, words_of([sum(xs)], dtype), [])[0] is True
    assert softhier_harness.compare(total, words_of([sum(xs[:-tail])], dtype), [])[0] is False
    assert softhier_harness.compare(total, words_of([sum(xs[5:])], dtype), [])[0] is False
    assert softhier_harness.compare(maximum, words_of([max(xs[:-tail])], dtype), [])[0] is False
    assert maximum["tol"] == 0.0


@pytest.mark.parametrize("dtype", ["f32", "f16"])
def test_an_fma_that_rounds_the_product_first_fails_its_check(dtype: str) -> None:
    """The row claims one rounding: its probes are a power of two fused and 0 unfused."""
    row = vector_row("fma", dtype)
    a, b, c = softhier_harness.vector_inputs("fma", dtype, 3)
    fused = [a_ * b_ + c_ for a_, b_, c_ in zip(a, b, c, strict=True)]
    unfused = [softhier_harness.rounded(a_ * b_, dtype) + c_ for a_, b_, c_ in zip(a, b, c, strict=True)]

    assert softhier_harness.compare(row, words_of(fused, dtype), [])[0] is True
    assert softhier_harness.compare(row, words_of(unfused, dtype), [])[0] is False


def test_the_product_bound_is_a_few_times_the_error_measured_on_gvsoc() -> None:
    measured = 2.2130849714876254e-4  # representative measured mma error

    assert measured < vector_row("mma", "f16")["tol"] <= 5 * measured


@pytest.mark.parametrize(("src", "dst"), [((300,), (16, 16)), ((300,), (200,)), ((16, 16), (64,))])
def test_a_copy_between_a_vector_and_a_matrix_or_runs_of_unequal_length_is_refused(
    src: tuple[int, int] | tuple[int], dst: tuple[int, int] | tuple[int]
) -> None:
    """No block of rows to take: the copy is refused for its shape, never an IndexError."""
    request = Request("softhier", "copy", {"src": Operand("global", "f32", src), "dst": shared("f32", *dst)})

    answer = ask(request, verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.SHAPE


def test_a_packed_tile_of_as_many_elements_as_a_run_is_one_run() -> None:
    request = Request("softhier", "copy", {"src": Operand("global", "f32", (256,)), "dst": shared("f32", 16, 16)})

    answer = ask(request, verify=False)

    assert isinstance(answer, Feasible) and answer.steps[0].spelling.endswith(", 1024)")


def test_whole_rows_of_a_matrix_are_one_run_that_starts_at_their_first_row() -> None:
    request = Request("softhier", "copy", {"src": Operand("global", "f32", (64, 32)), "dst": shared("f32", 8, 32)})

    answer = ask(request, verify=False)

    assert isinstance(answer, Feasible), answer
    assert answer.steps[0].spelling == "alloy_copy_1d(local(offset), hbm_west(node, offset) + row0 * 128, 1024)"


@pytest.mark.parametrize(("op", "names"), [("reduce_add", ("x", "y")), ("add", ("a", "b", "c")), ("fma", ("x", "y"))])
def test_a_vector_request_with_operands_its_row_does_not_take_is_invalid(op: str, names: tuple[str, ...]) -> None:
    answer = ask(Request("softhier", op, {name: shared("f32", 64) for name in names}), verify=False)

    assert isinstance(answer, Invalid) and answer.why is Why.OPERANDS


def test_a_reduction_of_no_elements_is_invalid() -> None:
    answer = ask(Request("softhier", "reduce_max", {"x": shared("f32", 0)}), verify=False)

    assert isinstance(answer, Invalid) and answer.why is Why.MALFORMED


@pytest.mark.parametrize("op", ["sqrt", "abs", "neg"])
def test_a_unary_vector_op_with_its_operand_is_answered_on_spatz(op: str) -> None:
    answer = ask(Request("softhier", op, {"x": shared("f32", 300)}), verify=False)

    assert isinstance(answer, Feasible) and answer.unit == "spatz", answer


@pytest.mark.parametrize("op", ["exp", "log", "pow", "tanh", "sin"])
def test_a_math_function_is_a_libm_free_rung_that_builds_under_fast_math(op: str) -> None:
    # SoftHier math answers avoid newlib calls (which halt GVSoC) and build cleanly under -ffast-math.
    answer = ask(Request("softhier", op, {"x": shared("f32", 300)}), verify=False)

    assert isinstance(answer, Feasible) and answer.unit == "spatz", answer
    (step,) = answer.steps
    assert step.spelling.startswith(f"alloy_{op}_f32_")
    assert not re.search(rf"(?<![\w]){op}f?\s*\(", answer.code), "the kernel calls scalar libm"
    assert not step.spelling.endswith("_strict"), "a strict rung needs IEEE semantics or libm"


def test_a_math_function_with_no_libm_free_rung_is_refused_with_the_reason() -> None:
    answer = ask(Request("softhier", "log1p", {"x": shared("f32", 300)}), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.NO_RUNG
    assert "libm" in answer.reason


def test_the_image_build_adds_the_whole_register_moves_gvsoc_lacks_with_their_rvv_encodings() -> None:
    # GCC emits vmv1r.v for vector register copies, so the image patch adds RVV whole-register moves.
    root = pathlib.Path(softhier.__file__).parents[3]
    patch = (root / "helpers" / "softhier_gvsoc_vmvnr.patch").read_text()
    added = dict(re.findall(r"^\+\s+Instr\('(vmv\dr\.v)'\s*,\s*Format_OPIVI,\s*'([01 -]+)'\)", patch, re.MULTILINE))

    # RVV 1.0: funct6 100111, vm 1, simm5 = nr - 1 in the vs1 field, funct3 OPIVI (011), opcode OP-V
    assert added == {f"vmv{n}r.v": f"100111 1 ----- {n - 1:05b} 011 ----- 1010111" for n in (1, 2, 4, 8)}
    assert all(f"vmv{n}r_v_exec" in patch for n in (1, 2, 4, 8))
    # SoftHier's Snitch cores (rv32imfdva) decode with the timed RVV model, not isa_rvv.py.
    assert "isa_gen/isa_rvv_timed.py" in patch and "include/isa/rv32v_timed.hpp" in patch
    assert "isa_gen/isa_rvv.py" not in patch
    assert "softhier_gvsoc_vmvnr.patch" in (root / "helpers" / "build_softhier.sh").read_text()


def test_the_harness_runs_one_worker_per_allocated_core_by_default() -> None:
    assert softhier.spec()["jobs"] == len(os.sched_getaffinity(0))


def test_the_image_build_reads_a_vector_instructions_source_at_its_operand_slot() -> None:
    # The image patch indexes vector instruction sources by operand slot so chained .vi/.vx shifts read the right
    # register.
    root = pathlib.Path(softhier.__file__).parents[3]
    patch = (root / "helpers" / "softhier_gvsoc_chaining.patch").read_text()
    fixed = re.findall(r"^\+\s+int in_reg = insn->in_regs\[insn->decoder_item->u\.insn\.args\[insn->nb_out_reg \+ i\]"
                       r"\.u\.reg\.id\];$", patch, re.MULTILINE)  # fmt: skip

    assert len(fixed) == 2
    assert "src/ara/ara_vcompute.cpp" in patch and "src/snitch_fast/snitch.cpp" in patch
    assert not re.search(r"^\+.*in_regs\[i\]\]", patch, re.MULTILINE)
    assert "softhier_gvsoc_chaining.patch" in (root / "helpers" / "build_softhier.sh").read_text()


#: The math functions the SoftHier harness has a reference for, binary ones taking (x, y).
MATH_FUNCTIONS = sorted(softhier_harness.MATH_UNARY) + sorted(softhier_harness.MATH_BINARY)


def strip_loop(kernel: str, binary: bool, call: str = "") -> str:
    """``fn(d, x[, y], n)`` over vl-strips, applying ``kernel`` (or the expression ``call`` of ``xv``) to each strip."""
    params = "float* d, const float* x, const float* y, int n" if binary else "float* d, const float* x, int n"
    args = "xv, __riscv_vle32_v_f32m1(y + i, vl)" if binary else "xv"
    return (f"void alloy_vec_{kernel}({params}) {{\n    for (int i = 0; i < n;) {{\n"
            "        size_t vl = __riscv_vsetvl_e32m1(n - i);\n"
            "        vfloat32m1_t xv = __riscv_vle32_v_f32m1(x + i, vl);\n"
            f"        __riscv_vse32_v_f32m1(d + i, {call or f'{kernel}({args})'}, vl);\n        i += vl;\n    }}\n}}\n")  # fmt: skip


def math_rows() -> list[Json]:
    """Every SoftHier math answer, at the default bound and at 1000 ulp (the fast rungs), as harness rows. A row holds
    its kernel to the kernel's own record: error_ulp ulp of a float32 result y is at most error_ulp * 2^-23 * |y|."""
    found: dict[str, Json] = {}
    for op in MATH_FUNCTIONS:
        binary = op in softhier_harness.MATH_BINARY
        operands = {"x": shared("f32", 300), "y": shared("f32", 300)} if binary else {"x": shared("f32", 300)}
        for bound in (None, 1000.0):
            answer = ask(Request("softhier", op, operands, max_ulp=bound), verify=False)
            if not isinstance(answer, Feasible):
                continue
            kernel = answer.steps[0].spelling
            found[kernel] = {"name": kernel, "op": op, "dtype": "f32", "kind": "binary" if binary else "unary",
                             "fn": f"alloy_vec_{kernel}", "code": f"{answer.code}\n{strip_loop(kernel, binary)}",
                             "tol": math_kernel(op, "f32", kernel.rsplit("_", 1)[1]).error_ulp * 2.0**-23}  # fmt: skip
        # f16 data: the f32 rung on widened elements; its error, then one f16 rounding (2^-11 relative)
        halves = {name: shared("f16", 300) for name in operands}
        answer = ask(Request("softhier", op, halves), verify=False)
        if not isinstance(answer, Feasible):
            continue
        rung = math_kernel(op, "f32", answer.code.split("_f32_", 1)[1].split("(", 1)[0])
        found[f"{op}_f16"] = {"name": f"alloy_{op}_f16", "op": op, "dtype": "f16", "kind": "binary" if binary else "unary",
                              "fn": f"alloy_{op}_f16", "code": answer.code,
                              "tol": 2.0**-11 + rung.error_ulp * 2.0**-23}  # fmt: skip
    return list(found.values())


@pytest.mark.rvv
@pytest.mark.parametrize("row", [r for r in math_rows() if r["dtype"] == "f16"], ids=lambda r: str(r["name"]))
def test_a_softhier_f16_math_answer_compiles_for_risc_v_vector(row: Json, tmp_path: pathlib.Path) -> None:
    unit = tmp_path / "f16.c"
    unit.write_text(str(row["code"]))

    build = subprocess.run([RISCV_CC, *RVV_FLAGS, "-ffast-math", "-c", str(unit), "-o", str(tmp_path / "f16.o")],
                           capture_output=True, text=True, check=False)  # fmt: skip

    assert build.returncode == 0, build.stderr


#: Probes of operand-slot hazards, each -x for a loaded x: a load chained into .vi and .vx shifts by 16 and 23 (the
#: bits split at the shift and joined again), and a .vf product with a float just loaded by the scalar core.
SLOT_PROBES = {
    f"slot_{form}{k}": f"__riscv_vfneg_v_f32m1(__riscv_vreinterpret_v_i32m1_f32m1(__riscv_vadd_vv_i32m1("
    f"__riscv_vsll_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(__riscv_vsrl_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1("
    f"__riscv_vreinterpret_v_f32m1_i32m1(xv)), {amount}, vl)), {amount}, vl), __riscv_vand_vv_i32m1("
    f"__riscv_vreinterpret_v_f32m1_i32m1(xv), __riscv_vmv_v_x_i32m1({(1 << k) - 1}, vl), vl), vl)), vl)"
    for form, amount_of in (("vi", str), ("vx", lambda k: "*(volatile int*)&SHIFT_" + str(k)))
    for k in (16, 23)
    for amount in (amount_of(k),)
} | {"slot_vf": "__riscv_vfmul_vf_f32m1(xv, *(volatile float*)&MINUS_ONE, vl)"}


def slot_rows() -> list[Json]:
    globals_ = "static int SHIFT_16 = 16, SHIFT_23 = 23;\nstatic float MINUS_ONE = -1.0f;\n"
    return [{"name": name, "op": "neg", "dtype": "f32", "kind": "unary", "fn": f"alloy_vec_{name}",
             "code": f"#include <riscv_vector.h>\n{globals_}{strip_loop(name, False, call)}", "tol": 1e-5}
            for name, call in SLOT_PROBES.items()]  # fmt: skip


#: Instruction sequences for GVSoC vector hazards, each computing -x for a loaded x in v1 in assembly so no compiler
#: choice hides it: splatting a scalar register the core immediately reuses, a load chained into .vi shifts, and a
#: whole-register move.
ASM_PROBES = {
    "gvsoc_splat_of_a_reused_register": "li t0, 0x80000000\nvmv.v.x v4, t0\nli t0, 0\nvxor.vv v2, v1, v4\n",
    "gvsoc_load_chained_into_vi_shifts": "vsrl.vi v2, v1, 16\nvsll.vi v2, v2, 16\nvsll.vi v3, v1, 16\n"
    "vsrl.vi v3, v3, 16\nvor.vv v2, v2, v3\nvfsgnjn.vv v2, v2, v2\n",
    "gvsoc_whole_register_move": "vmv1r.v v2, v1\nvfsgnjn.vv v2, v2, v2\n",
}


def asm_rows() -> list[Json]:
    def code(name: str, body: str) -> str:
        lines = "".join(
            f'            "{line}\\n"\n' for line in ("vle32.v v1, (%[x])", *body.splitlines(), "vse32.v v2, (%[d])")
        )
        return (
            "#include <stddef.h>\n"
            f"void alloy_vec_{name}(float* d, const float* x, int n) {{\n"
            "    for (int i = 0; i < n;) {\n        size_t vl;\n"
            '        __asm__ volatile("vsetvli %[vl], %[left], e32, m1, ta, ma\\n"\n'
            f"{lines}"
            '            : [vl] "=&r"(vl) : [left] "r"(n - i), [x] "r"(x + i), [d] "r"(d + i)\n'
            '            : "t0", "v1", "v2", "v3", "v4", "memory");\n'
            "        i += vl;\n    }\n}\n"
        )

    return [{"name": name, "op": "neg", "dtype": "f32", "kind": "unary", "fn": f"alloy_vec_{name}",
             "code": code(name, body), "tol": 0.0} for name, body in ASM_PROBES.items()]  # fmt: skip


def test_every_math_function_with_a_softhier_answer_has_a_harness_row() -> None:
    names = {row["op"] for row in math_rows()}

    assert names == set(MATH_FUNCTIONS) - {"log1p"}, names
    assert {row["op"] for row in math_rows() if row["dtype"] == "f16"} == names


@pytest.mark.softhier
def test_every_softhier_math_answer_and_operand_slot_probe_runs_correct_on_gvsoc() -> None:
    # Runs all SoftHier math answers, operand-slot probes, and assembly probes on GVSoC and checks every verdict.
    image = os.environ.get("SOFTHIER_IMAGE")
    rows = math_rows() + slot_rows() + asm_rows()

    output = softhier.run_harness(image=pathlib.Path(image) if image else None, rows=rows)

    found = [json.loads(line.split(" ", 1)[1]) for line in output.splitlines() if line.startswith("SOFTHIER-VERDICT ")]
    assert sorted(v["name"] for v in found) == sorted(r["name"] for r in rows)
    assert all(v["ok"] for v in found), [v for v in found if not v["ok"]]


def test_a_lookup_by_the_sdk_call_answers_the_row_that_spells_it(capsys: pytest.CaptureFixture[str]) -> None:
    """Looking up a SoftHier SDK call name (such as ``flex_dma_async_1d``) returns the matching row."""
    code = main(["lookup", "softhier", "flex_dma_async_1d", "void*"])

    printed = capsys.readouterr().out
    assert code == 0
    assert printed.startswith("softhier/flex_dma_async_1d: flex_dma_async_1d is the copy row")
    assert "copy_1d on idma: flex_dma_async_1d(dst, src, bytes)" in printed


def test_a_copy_needs_no_element_type_and_names_its_address_forms(capsys: pytest.CaptureFixture[str]) -> None:
    """Looking up ``copy`` requires no element type and lists all copy rows along with their address forms."""
    code = main(["lookup", "softhier", "copy"])

    printed = capsys.readouterr().out
    assert code == 0 and "copy_1d on idma" in printed and "copy_2d on idma" in printed
    assert "copy_remote on idma" in printed  # the copy to or from another cluster's TCDM (remote_cid)
    assert printed.count("local(offset) for this cluster's TCDM") == 3
    assert "the kernel's in0, in1, in2 or out plus a byte offset" in printed


def test_a_typed_row_looked_up_without_a_type_lists_the_types_it_has(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["lookup", "softhier", "mma"])

    assert code == 2 and "name an element type: lookup softhier mma <dtype>, one of f16" in capsys.readouterr().err


@pytest.mark.parametrize("op", ["add", "pow"])
def test_operands_in_two_layouts_are_refused_and_in_one_layout_are_answered(op: str) -> None:
    """Reproducer (never remove): SoftHier paired wrong elements of a row-major and a column-major matrix."""
    rows, columns = shared("f32", 64, 64), Operand("shared", "f32", (64, 64), "col_major")

    mixed = ask(Request("softhier", op, {"x": rows, "y": columns}), verify=False)
    same = ask(Request("softhier", op, {"x": columns, "y": columns}), verify=False)

    assert isinstance(mixed, Infeasible) and mixed.why is Why.LAYOUT, mixed
    assert mixed.nearest == ("x shared:f32:64x64, y shared:f32:64x64",)
    assert isinstance(same, Feasible), same


def test_a_copy_of_a_part_of_a_column_major_matrix_is_refused() -> None:
    """Reproducer (never remove): a copy of 32 rows of a column-major matrix moved its first 32 columns."""
    operands = {"src": Operand("global", "f16", (64, 64), "col_major"),
                "dst": Operand("shared", "f16", (32, 64), "col_major")}  # fmt: skip

    answer = ask(Request("softhier", "copy", operands), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.LAYOUT, answer


def test_an_f64_math_function_is_refused_with_the_types_that_were_checked() -> None:
    """Reproducer (never remove): an f64 math answer claimed a compile that no check ever ran."""
    answer = ask(Request("softhier", "exp", {"x": shared("f64", 300)}), verify=False)

    assert isinstance(answer, Infeasible) and answer.why is Why.ELEMENT_TYPE, answer
    assert answer.nearest == ("x shared:f32:300", "x shared:f16:300")
