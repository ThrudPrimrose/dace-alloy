# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent studies' runner and the SoftHier judge (agents/): what they read, and how the judge decides."""

import importlib.util
import json
import math
import pathlib
import struct
import sys
from types import ModuleType

import pytest

from alloy.isa import softhier

AGENTS = pathlib.Path(__file__).resolve().parent.parent / "agents"


def loaded(path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def host() -> ModuleType:
    return loaded(AGENTS / "softhier" / "host.py")


def test_the_judge_runs_the_configuration_the_table_was_checked_on() -> None:
    assert (AGENTS / "softhier" / "alloy_v1.py").read_text() == softhier.arch()


def test_softhier_runs_the_tenstorrent_tasks_and_the_running_example() -> None:
    tensix = json.loads((AGENTS / "tensix" / "agents" / "tasks.json").read_text())
    ours = json.loads((AGENTS / "softhier" / "tasks.json").read_text())

    assert ours[:-1] == tensix and ours[-1]["name"] == "gemm64"


def test_the_judge_accepts_the_reference_and_refuses_one_wrong_element(host: ModuleType) -> None:
    task = host.TASKS["tsvc_2_s251"]
    data = host.inputs(task)
    ref = host.reference(task, data)
    words = [struct.unpack("<I", struct.pack("<f", r))[0] for r in ref]
    wrong = [*words[:7], struct.unpack("<I", struct.pack("<f", ref[7] * 1.01 + 1e-3))[0], *words[8:]]

    assert host.compare(task, words, ref)[0]
    ok, _, why = host.compare(task, wrong, ref)
    assert not ok and why.startswith("element 7")


def test_a_reduce_is_graded_on_the_sum_of_the_cluster_partials(host: ModuleType) -> None:
    task = host.TASKS["tsvc_2_s311"]
    (total,) = host.reference(task, host.inputs(task))
    parts = [total / 4] * 4
    words = [struct.unpack("<I", struct.pack("<f", p))[0] for p in parts]

    assert host.compare(task, words, [total])[0]
    assert not host.compare(task, words[:3], [total])[0]
    assert math.isclose(sum(parts), total)


SOFTHIER_TASKS = [
    *json.loads((AGENTS / "softhier" / "tasks.json").read_text()),
    *json.loads((AGENTS / "softhier" / "e3" / "tasks.json").read_text()),
]


@pytest.mark.parametrize("name", SOFTHIER_TASKS, ids=lambda t: t["name"])
def test_every_task_has_a_scalar_reference_kernel(host: ModuleType, name: dict[str, object]) -> None:
    kernel = host.reference_kernel(name)

    assert "void alloy_kernel(" in kernel and "flex_dma_async_wait_all();" in kernel


def test_a_task_line_with_a_temporary_becomes_one_c_statement_per_line(host: ModuleType) -> None:
    kernel = host.reference_kernel(host.TASKS["tsvc_2_s251"])

    assert "const float s = (b[i] + (c[i] * d[i])); a[i] = (s * s);" in kernel


@pytest.mark.parametrize("name", ["tsvc_2_va", "tsvc_2_s311"])
def test_an_output_that_is_no_input_links_into_hbm_with_the_inputs(host: ModuleType, name: str) -> None:
    task = host.TASKS[name]
    program = host.program(task, "", host.inputs(task))

    assert '__attribute__((section(".data"))) uint32_t alloy_out[' in program  # in .bss GVSoC cannot reach it


def test_the_reference_carries_its_own_math_since_the_cores_cannot_run_libm(host: ModuleType) -> None:
    kernel = host.reference_kernel(host.TASKS["transc_log_sincos_sum"])

    assert "alloy_ref_logf(x[i])" in kernel and "alloy_ref_cosf(t[i])" in kernel and "alloy_ref_sinf(t[i])" in kernel
    assert "#include <math.h>" not in kernel


def test_the_runner_reads_each_studys_spec_and_tasks(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")

    assert "tsvc_2_va" in run_agent.call("read_file", {"path": "agents/tasks.json"}, tmp_path)[0]
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    assert "alloy_kernel" in run_agent.call("read_file", {"path": "SPEC.md"}, tmp_path)[0]
    assert run_agent.call("write_file", {"path": "../escape", "content": "x"}, tmp_path)[0].startswith("error")


def half_words(values: list[float]) -> list[int]:
    return [struct.unpack("<H", struct.pack("<e", x))[0] for x in values]


def test_the_dual_gemm_is_graded_on_both_products(host: ModuleType) -> None:
    task = host.TASKS["e3_dual_gemm"]
    ref = host.reference(task, host.inputs(task))
    words = half_words(ref)
    only_c = words[:4096] + half_words([0.0] * 4096)

    assert len(ref) == 2 * 64 * 64 and host.compare(task, words, ref)[0]
    assert not host.compare(task, only_c, ref)[0]


def test_the_gemm_epilogue_scales_the_product_and_c(host: ModuleType) -> None:
    task = host.TASKS["e3_gemm"]
    data = host.inputs(task)
    ref = host.reference(task, data)
    ab = host.product(data["A"], data["B"], 0, 0)

    assert math.isclose(ref[0], 1.5 * ab + 1.2 * data["C"][0])
    assert not math.isclose(ref[0], ab + data["C"][0])


def test_the_attention_rows_are_convex_combinations_of_v(host: ModuleType) -> None:
    task = host.TASKS["e3_attention"]
    data = host.inputs(task)
    out = host.reference(task, data)
    column = [data["V"][j * 64] for j in range(128)]

    assert len(out) == 128 * 64 and all(min(column) <= out[i * 64] <= max(column) for i in range(128))


def test_graupel_is_graded_per_rate_against_the_bench_reference(host: ModuleType) -> None:
    task = host.TASKS["e3_graupel"]
    data = host.inputs(task)
    ref = host.reference(task, data)
    words = [struct.unpack("<I", struct.pack("<f", r))[0] for r in ref]
    worst = max(range(len(ref)), key=lambda i: abs(ref[i]))
    wrong = words[:worst] + [0] + words[worst + 1 :]

    assert len(data["state"]) == 9 * 1024 and len(ref) == 36 * 1024
    assert host.compare(task, words, ref)[0]
    ok, _, why = host.compare(task, wrong, ref)
    assert not ok and why.startswith(f"element {worst}")


@pytest.mark.parametrize(
    ("name", "n"), [("e3_gemm", 64), ("e3_dual_gemm", 64), ("e3_attention", 128), ("e3_graupel", 1024)]
)
def test_an_e3_kernel_is_called_with_its_size_and_a_zeroed_output(host: ModuleType, name: str, n: int) -> None:
    task = host.TASKS[name]
    program = host.program(task, "", host.inputs(task))

    assert f"(uint64_t)(uintptr_t)alloy_out, {n});" in program
    assert f"alloy_out[{host.outputs(task)}] = {{0}};" in program


def test_the_graupel_reference_carries_exp_and_pow(host: ModuleType) -> None:
    kernel = host.reference_kernel(host.TASKS["e3_graupel"])

    assert "static inline float alloy_ref_expf(" in kernel and "alloy_ref_powf(qs * rho, 0.8f)" in kernel
    assert "#include <math.h>" not in kernel
