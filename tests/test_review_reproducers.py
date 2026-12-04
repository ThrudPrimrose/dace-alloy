# Copyright 2026 ETH Zurich and the Alloy authors.
"""Regression and reproducer tests for correctness bugs found during the 20-agent code review."""

import ast
import math
import pathlib
import subprocess
import tempfile
from typing import Any

import numpy as np
import pytest

from alloy import machine
from alloy.backend import build
from alloy.heuristics import predict, ranges
from alloy.isa import mathcheck, mathkernels


def test_ranges_sinh_negative_overflow_does_not_invert_interval() -> None:
    """Reproducer: safe() previously returned +inf on negative overflow, inverting sinh([-1000, 1])."""
    ev = ranges.Evaluation({"x": ranges.Interval(-1000.0, 1.0)}, [])
    got = ranges.expression(ast.parse("sinh(x)", mode="eval").body, ev)
    assert got is not None
    assert got.lo == -math.inf
    assert got.lo <= got.hi
    assert math.isclose(got.hi, math.sinh(1.0))


def test_ranges_log_at_zero_and_log1p_at_minus_one_are_unproven() -> None:
    """Reproducer: log([0, 10]) and log1p([-1, 10]) previously produced NaN endpoints that join() silently dropped."""
    for expr, interval in (
        ("log(x)", ranges.Interval(0.0, 10.0)),
        ("log2(x)", ranges.Interval(0.0, 10.0)),
        ("log10(x)", ranges.Interval(0.0, 10.0)),
        ("log1p(x)", ranges.Interval(-1.0, 10.0)),
    ):
        ev = ranges.Evaluation({"x": interval}, [])
        assert ranges.expression(ast.parse(expr, mode="eval").body, ev) is None


def test_ranges_sin_cos_on_infinite_input_are_unproven() -> None:
    """Reproducer: sin(+-inf) is NaN, so sin/cos over an unbounded interval must not claim [-1, 1]."""
    for fn in ("sin", "cos"):
        ev = ranges.Evaluation({"x": ranges.EVERYTHING}, [])
        assert ranges.expression(ast.parse(f"{fn}(x)", mode="eval").body, ev) is None
        ev_fin = ranges.Evaluation({"x": ranges.Interval(-100.0, 100.0)}, [])
        assert ranges.expression(ast.parse(f"{fn}(x)", mode="eval").body, ev_fin) == ranges.Interval(-1.0, 1.0)


def test_ranges_contract_parses_negative_exponents_and_negative_upper_bounds() -> None:
    """Reproducer: SPAN and ABOVE regexes rejected negative exponents (1e-6) and negative upper bounds."""
    assert ranges.contract("finite, 1e-6 <= x <= 10.0", "f64") == ranges.Interval(1e-6, 10.0)
    assert ranges.contract("finite, -10.0 <= x <= -1e-3", "f64") == ranges.Interval(-10.0, -1e-3)
    above = ranges.contract("finite, x > 1e-6", "f64")
    assert above is not None and above.lo > 1e-6


def test_ranges_add_sub_inf_and_int_pow_closed_form() -> None:
    """Reproducer: inf + (-inf) leaked NaN endpoints; x**2 on [0, inf] lost non-negativity; large k looped O(k)."""
    ev_inf = ranges.Evaluation(
        {"a": ranges.Interval(math.inf, math.inf), "b": ranges.Interval(-math.inf, -math.inf)}, []
    )
    added = ranges.expression(ast.parse("a + b", mode="eval").body, ev_inf)
    assert added is not None and added == ranges.EVERYTHING
    assert not (math.isnan(added.lo) or math.isnan(added.hi))

    ev_pow = ranges.Evaluation({"x": ranges.Interval(0.0, math.inf)}, [])
    sq = ranges.expression(ast.parse("x ** 2", mode="eval").body, ev_pow)
    assert sq == ranges.Interval(0.0, math.inf)

    ev_big = ranges.Evaluation({"x": ranges.Interval(-2.0, 3.0)}, [])
    big = ranges.expression(ast.parse("x ** 1000000", mode="eval").body, ev_big)
    assert big == ranges.Interval(0.0, math.inf)


def test_ranges_unreadable_tasklet_poisons_written_transient() -> None:
    """Reproducer: an unreadable tasklet previously returned writes=[] and left stale proven ranges intact."""
    import dace

    sdfg = dace.SDFG("poison_test")
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("t", [4], dace.float64, transient=True)
    sdfg.add_array("y", [4], dace.float64)
    st = sdfg.add_state()
    ax = st.add_read("x")
    at1 = st.add_access("t")
    at2 = st.add_access("t")
    ay = st.add_write("y")
    t1 = st.add_tasklet("t1", {"a"}, {"b"}, "b = a")
    t2 = st.add_tasklet("t2", {"a"}, {"b"}, "b = a;", language=dace.Language.CPP)
    t3 = st.add_tasklet("t3", {"a"}, {"b"}, "b = exp(a)")
    st.add_edge(ax, None, t1, "a", dace.Memlet("x[0]"))
    st.add_edge(t1, "b", at1, None, dace.Memlet("t[0]"))
    st.add_edge(at1, None, t2, "a", dace.Memlet("t[0]"))
    st.add_edge(t2, "b", at2, None, dace.Memlet("t[0]"))
    st.add_edge(at2, None, t3, "a", dace.Memlet("t[0]"))
    st.add_edge(t3, "b", ay, None, dace.Memlet("y[0]"))

    known, _ = ranges.scope_ranges(sdfg, {"x": ranges.Interval(0.0, 1.0)})
    assert known["t"] is None


def test_predict_comment_regex_preserves_aarch64_immediates() -> None:
    """Reproducer: split('#', 1) truncated AArch64 instructions like 'ldr q0, [x0, #16]' at '#'."""
    assert predict.COMMENT.sub("", "q0, [x0, #16]").strip() == "q0, [x0, #16]"
    assert predict.COMMENT.sub("", "x8, x8, #4 // increment").strip() == "x8, x8, #4"
    assert predict.COMMENT.sub("", "0x10(%rdi), %zmm0  # 0x401000 <sym>").strip() == "0x10(%rdi), %zmm0"


def test_predict_moved_memory_handles_decimal_and_rejects_bare_minus() -> None:
    """Reproducer: MEMORY matched bare '-' (ValueError) and parsed decimal displacements in base 16."""
    insn_dec = predict.Instruction(0, "vmovupd", "16(%rdi), %ymm0")
    assert predict.moved_memory(insn_dec, "16(%rdi)") == (16, "%rdi")
    insn_hex = predict.Instruction(0, "vmovupd", "-0x20(%rdi), %ymm0")
    assert predict.moved_memory(insn_hex, "-0x20(%rdi)") == (-32, "%rdi")
    insn_bad = predict.Instruction(0, "vmovupd", "-(%rdi), %ymm0")
    assert predict.moved_memory(insn_bad, "-(%rdi)") is None


def test_verify_exact_rejects_dtype_mismatch() -> None:
    """Reproducer: compare('exact') previously compared bytes without checking dtype (int32(0) == float32(0.0))."""
    from alloy.evaluate import verify

    ref = np.array([0], dtype=np.int32)
    val = np.array([0.0], dtype=np.float32)
    assert verify.compare("exact", ref, val, length=1, datatype="int32").status == "fail"


def test_machine_sysfs_mib_gib_and_openmp_stack_suffixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer: parse_sysfs_size previously rejected M/G; openmp_stack_bytes crashed on MB/KB/GB."""
    assert machine.parse_sysfs_size("32K") == 32 << 10
    assert machine.parse_sysfs_size("16M") == 16 << 20
    assert machine.parse_sysfs_size("1G") == 1 << 30
    monkeypatch.setenv("OMP_STACKSIZE", "8MB")
    assert machine.openmp_stack_bytes() == 8 << 20
    monkeypatch.setenv("OMP_STACKSIZE", "512KB")
    assert machine.openmp_stack_bytes() == 512 << 10


def test_mathkernels_unary_plus_is_not_negated() -> None:
    """Reproducer: Renderer.constant negated any ast.UnaryOp, turning +1.5 into -1.5."""
    renderer = mathkernels.Renderer("scalar", "f64")
    node = ast.parse("+1.5", mode="eval").body
    assert isinstance(node, ast.UnaryOp)
    rendered = renderer.constant(node)
    assert "-" not in rendered and "1.5" in rendered


def test_mathcheck_spacing_at_flt_max_is_finite() -> None:
    """Reproducer: nextafterf(FLT_MAX, INFINITY) - FLT_MAX was INF, turning finite errors into 0 ULP."""
    body = mathcheck.DRIVER.split("static double spacing")[1].split("static void compare")[0].replace("@SUFFIX@", "f")
    src = (
        "#include <float.h>\n"
        "#include <math.h>\n"
        "#include <stdio.h>\n"
        "typedef float lane;\n"
        "typedef double ref_t;\n"
        f"static double spacing{body}\n"
        'int main(void) { double s = spacing((double)FLT_MAX); printf("%.6e\\n", s); return isfinite(s) && s > 0 ? 0 : 1; }\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
        c_file = pathlib.Path(tmp) / "sp.c"
        exe = pathlib.Path(tmp) / "sp"
        c_file.write_text(src)
        subprocess.run(["cc", "-O2", str(c_file), "-lm", "-o", str(exe)], check=True)
        done = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert float(done.stdout.strip()) > 0.0


def test_build_write_source_does_not_cross_dedup_languages(tmp_path: pathlib.Path) -> None:
    """Reproducer: write_source previously reused a .c path for a .cpp candidate with identical text."""
    from alloy import configuration_matrix
    from alloy.backend.candidates import Candidate

    matrix = configuration_matrix.load()
    renders: dict[Any, pathlib.Path] = {}
    texts: dict[tuple[str, str], pathlib.Path] = {}
    fake_scope: Any = object()
    p_c = build.write_source(fake_scope, Candidate("c", "gcc"), matrix, tmp_path, renders, texts)
    p_cpp = build.write_source(fake_scope, Candidate("cpp", "gcc"), matrix, tmp_path, renders, texts)
    assert p_c.suffix == ".c"
    assert p_cpp.suffix == ".cpp"
    assert p_c != p_cpp
