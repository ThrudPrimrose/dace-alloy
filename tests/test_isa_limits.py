# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""On-chip memory budgets (alloy.isa.limits) and the card's kernel API index (alloy.targets.tensix.api)."""

import pathlib
import subprocess
import sys
import tomllib

from alloy.isa import limits
from alloy.targets.softhier import isa as softhier_isa
from alloy.targets.tensix import api as tensix_api

SKILLS = pathlib.Path(limits.__file__).resolve().parent.parent / "hb_plugin" / "skills"


def budget(target: str, name: str) -> int:
    return int(next(limit["bytes"] for limit in limits.LIMITS[target]["limit"] if limit["name"] == name))


def test_gh200_budgets_are_the_cuda_guides_48_kb_static_and_227_kb_opt_in() -> None:
    guide = (SKILLS / "docs-md-sm90-33-compute-capabilities" / "SKILL.md").read_text()
    assert "up to 227 KB of shared memory" in guide and "over 48 KB per block" in guide
    assert (budget("sm90", "static"), budget("sm90", "default"), budget("sm90", "opt-in")) == (
        48 * 1024,
        48 * 1024,
        227 * 1024,
    )


def test_mi300a_lds_is_the_cdna3_manuals_64_kb_per_workgroup() -> None:
    manuals = "".join(p.read_text() for p in SKILLS.glob("docs-md-gfx942-*/SKILL.md"))
    assert "One work-group can request up to 64 kB memory" in manuals
    assert budget("gfx942", "lds") == 64 * 1024


def test_softhier_tcdm_is_the_cluster_size_of_its_isa_table() -> None:
    table = tomllib.loads(softhier_isa.ROWS_PATH.read_text())
    assert budget("softhier", "tcdm") == table["target"]["config"]["cluster_tcdm_size"] == 0x100000


def test_static_and_dynamic_bytes_over_the_tensix_l1_are_reported_with_the_excess() -> None:
    sut = limits.lines("blackhole", static=1_540_096 + 3 * 8192, dynamic=0)  # the ttsim probe's CBs, which threw
    assert "    static + dynamic = 1564672 B: OVER by 93248 B" in sut


def test_a_cuda_kernel_over_48_kb_static_fits_only_the_opt_in_budget_as_dynamic() -> None:
    sut = limits.lines("gh200", static=0, dynamic=100 * 1024)
    assert [line.strip() for line in sut if line.strip().startswith("static")] == [
        "static: 49152 B (48 KiB): statically sized __shared__ arrays: at most 48 KB per block",
        "static = 0 B: fits",
        "static + dynamic = 102400 B: OVER by 53248 B",
        "static + dynamic = 102400 B: fits",
    ]


def test_a_target_without_a_scratchpad_exits_3_and_an_overflow_exits_2() -> None:
    def code(*args: str) -> int:
        return subprocess.run([sys.executable, "-m", "alloy.isa", "limits", *args], capture_output=True).returncode

    assert (code("avx512"), code("tensix", "--static", "2000000"), code("mi300a", "--dynamic", "65536")) == (3, 2, 0)


def test_the_card_api_gives_matmul_tiles_its_six_parameters() -> None:
    sut = tensix_api.answer("matmul_tiles")
    six = ("matmul_tiles(uint32_t in0_cb_id, uint32_t in1_cb_id, uint32_t in0_tile_index, "
           "uint32_t in1_tile_index, uint32_t idst, const uint32_t transpose)")  # fmt: skip
    assert sut is not None and six in sut


def test_a_missing_init_names_the_init_its_header_declares() -> None:
    sut = tensix_api.answer("mul_unary_tile_init")
    assert sut is not None and "declares no such function" in sut and "binop_with_scalar_tile_init" in sut


def test_a_reduction_lookup_defines_reduce_op_and_dim_before_the_header() -> None:
    sut = subprocess.run([sys.executable, "-m", "alloy.isa", "lookup", "tensix", "reduce_max_row", "f32"],
                         capture_output=True, text=True).stdout  # fmt: skip
    assert "#define REDUCE_OP PoolType::MAX #define REDUCE_DIM ReduceDim::REDUCE_ROW #include" in sut


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "alloy.isa", *args], capture_output=True, text=True)


def test_the_machine_of_one_target_names_only_its_own_spellings() -> None:
    sut = run("model", "mi300a").stdout
    assert "  scratchpad (`shared`): LDS (`lds`)" in sut and "  `wait` on that copy (`--on`): `vmcnt`, `lgkmcnt`" in sut
    assert "TCDM" not in sut and "wgmma" not in sut


def test_a_request_led_by_the_tools_own_name_runs_the_command_it_names() -> None:
    sut = run("ask", "limits", "softhier", "--static", "1048577")
    assert sut.returncode == 2 and "static + dynamic = 1048577 B: OVER by 1 B" in sut.stdout
