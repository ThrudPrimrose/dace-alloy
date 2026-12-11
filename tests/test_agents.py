# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent studies' runner and the SoftHier judge (agents/): what they read, and how the judge decides."""

import importlib.util
import json
import math
import pathlib
import struct
import subprocess
import sys
import time
from types import ModuleType
from typing import Any

import pytest

from alloy.targets.softhier import isa as softhier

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


def test_a_simulation_past_its_limit_leaves_no_simulator_running(
    host: ModuleType, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproducer (12-05 run 931616): gvsoc's simulator, a grandchild, kept running after the timeout ended gvsoc."""
    launcher = tmp_path / "install" / "bin" / "gvsoc"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(f"#!/bin/sh\nsh -c 'echo $$ > {tmp_path}/simulator; exec sleep 60'\n")
    launcher.chmod(0o755)
    monkeypatch.setenv("SOFTHIER_GVSOC", str(tmp_path))
    monkeypatch.setattr(host, "RUN_TIMEOUT", 1)

    with pytest.raises(subprocess.TimeoutExpired):
        host.simulate(tmp_path)

    stat = pathlib.Path(f"/proc/{int((tmp_path / 'simulator').read_text())}/stat")
    # SIGKILL closes the pipes before the kernel marks the process a zombie, so it may still read "R" (CI 12-09).
    deadline = time.monotonic() + 5
    while True:
        try:  # the process may be reaped between a check and the read (flaky 12-06), so read once
            state = stat.read_text().split(") ")[1][0]
        except FileNotFoundError:
            state = "gone"
        if state in ("gone", "Z") or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert state in ("gone", "Z")  # gone, or killed and not yet reaped


def test_the_score_tool_waits_for_a_full_build_and_simulation_and_names_both(
    host: ModuleType, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproducer (12-05 run 931616): a simulation hang reached the 600 s build limit and read "the build ran past"."""
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    monkeypatch.setenv("SOFTHIER_IMAGE", "softhier.sif")
    limits: list[float] = []

    def hang(argv: list[str], **kwargs: float) -> None:
        limits.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(run_agent.subprocess, "run", hang)

    answer = run_agent.score_softhier("e3_gemm", tmp_path)

    assert limits[0] > host.BUILD_TIMEOUT + host.RUN_TIMEOUT
    assert answer == f"error: the build and simulation ran past {limits[0]} s"


def test_docs_facts_gives_the_docs_tools_and_names_the_catalog_page(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    monkeypatch.setenv("SOFTHIER_IMAGE", "softhier.sif")

    def names(config: str) -> list[str]:
        return [t["function"]["name"] for t in run_agent.tools_for("softhier", config)]

    assert names("docs-facts") == names("docs")
    assert "ask" not in names("docs-facts")
    assert "alloy/FACTS.md" in run_agent.brief("e3_gemm", "docs-facts", 1, 1)
    assert "alloy/FACTS.md" not in run_agent.brief("e3_gemm", "docs", 1, 1)


def test_tool_nocheck_keeps_the_lookup_and_refuses_only_the_sequence_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    monkeypatch.setattr(run_agent, "SEQUENCE_CHECK", False)
    monkeypatch.setenv("SOFTHIER_IMAGE", "softhier.sif")
    monkeypatch.setenv("ALLOY_REPO", str(AGENTS.parent))

    def names(config: str) -> list[str]:
        return [t["function"]["name"] for t in run_agent.tools_for("softhier", config)]

    assert names("tool-nocheck") == names("tool")
    assert "no `ask ask-all`" in run_agent.brief("e3_gemm", "tool-nocheck", 1, 1)
    assert run_agent.call("ask", {"args": "ask-all softhier"}, tmp_path, "e3_gemm")[0].startswith("error: this")
    assert "redmule" in run_agent.call("ask", {"args": "lookup softhier mma f16"}, tmp_path, "e3_gemm")[0]


def test_tool_raw_names_the_instructions_but_drops_the_notes_and_the_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    monkeypatch.setattr(run_agent, "RAW", True)
    monkeypatch.setenv("SOFTHIER_IMAGE", "softhier.sif")
    monkeypatch.setenv("ALLOY_REPO", str(AGENTS.parent))
    request = {"args": "ask softhier mma --a shared:f16:64x64 --b shared:f16:64x64 --c shared:f16:64x64"}

    answer = run_agent.call("ask", request, tmp_path, "e3_gemm")[0]

    assert "flex_redmule_trigger(" in answer
    assert "flex_redmule_wait() blocks" not in answer
    assert "#include" not in answer
    assert "write the operand preparation and the waits yourself" in run_agent.brief("e3_gemm", "tool-raw", 1, 1)
    assert [t["function"]["name"] for t in run_agent.tools_for("softhier", "tool-raw")] == [
        t["function"]["name"] for t in run_agent.tools_for("softhier", "tool")
    ]


def test_the_facts_page_holds_the_catalogs_softhier_rows_and_the_blocking_wait() -> None:
    sys.path.insert(0, str(AGENTS / "tools"))
    facts = loaded(AGENTS / "tools" / "facts.py")

    page = facts.page("softhier")

    assert "flex_redmule_wait() blocks" in page
    assert "softhier/f16/mma: mma on redmule" in page
    assert "1048576 B" in page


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


def test_a_larger_size_is_checked_on_a_prime_stride_sample_of_the_full_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The size study regrades the 64 x 64 kernels at E3_N=1024: the judge prints and compares every 67th element,
    and the sampled reference equals the full one at those elements."""
    monkeypatch.setenv("E3_N", "256")
    monkeypatch.setenv("E3_SEQ", "256")
    sut = loaded(AGENTS / "softhier" / "host.py")
    gemm, dual = sut.TASKS["e3_gemm"], sut.TASKS["e3_dual_gemm"]
    data = sut.inputs(gemm)
    step = sut.stride(sut.outputs(dual))

    sampled = sut.reference(gemm, data, 7)
    full_at = [
        1.2 * data["C"][e] + 1.5 * sut.product(data["A"], data["B"], *divmod(e, 256)) for e in range(0, 256 * 256, 7)
    ]
    source = sut.program(dual, "void alloy_kernel(uint64_t a, uint64_t b, uint64_t c, uint64_t o, uint32_t n) {}",
                         sut.inputs(dual))  # fmt: skip

    assert (sut.stride(sut.outputs(gemm)), step) == (1, 11)  # 65,536 outputs whole; 131,072: the prime at or above 8
    assert sampled == full_at
    assert f"% {step}u == 0" in source and ", 256);" in source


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


def test_every_study_exposes_graupel_ref_and_mentions_it_in_spec(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer: e3_graupel omitted its microphysics formulas from shared files, causing 0/60 on SoftHier.
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    for study_name, study_dir in run_agent.STUDIES.items():
        monkeypatch.setattr(run_agent, "STUDY", study_dir)
        text, stop = run_agent.call("read_file", {"path": "graupel_ref.h"}, tmp_path)
        assert not stop and "graupel_cell(" in text and "G_TMELT" in text, study_name
        spec_text = (study_dir / "SPEC.md").read_text()
        assert "graupel_ref.h" in spec_text, study_name


def test_pacer_enforces_max_parallel_concurrency_slots(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproducer: without in-flight slot tracking, concurrent jobs exceeded max_parallel_requests (10/key).
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setenv("KEY_MAX_PARALLEL", "2")
    pacer = tmp_path / "pacer"

    key1, wait1, slot1 = run_agent.take_send(["k-alpha"], pacer)
    key2, wait2, slot2 = run_agent.take_send(["k-alpha"], pacer)
    key3, wait3, slot3 = run_agent.take_send(["k-alpha"], pacer)
    assert (key1, wait1) == ("k-alpha", 0.0) and slot1 is not None
    assert (key2, wait2) == ("k-alpha", 0.0) and slot2 is not None
    assert key3 is None and wait3 > 0.0 and slot3 is None

    run_agent.release_slot(slot1)
    key4, wait4, slot4 = run_agent.take_send(["k-alpha"], pacer)
    assert (key4, wait4) == ("k-alpha", 0.0) and slot4 is not None
    run_agent.release_slot(slot2)
    run_agent.release_slot(slot4)


def test_run_agent_nudges_text_only_reply_before_ending(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer: a single text-only turn previously aborted episodes with no kernel written.
    sys.path.insert(0, str(AGENTS))
    run_agent = loaded(AGENTS / "run_agent.py")
    out_dir = tmp_path / "sub"
    key_file = tmp_path / "key.txt"
    key_file.write_text("test-key\n")
    ep_file = tmp_path / "endpoint.json"
    ep_file.write_text(json.dumps({"url": "http://127.0.0.1:9999/v1", "model": "mock", "key_file": str(key_file)}))

    replies = iter(
        [
            {
                "usage": {"total_tokens": 100, "completion_tokens": 20},
                "choices": [{"message": {"role": "assistant", "content": "Here is kernel.c in text"}}],
            },
            {
                "usage": {"total_tokens": 120, "completion_tokens": 30},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(
                                            {"path": "kernel.c", "content": "void alloy_kernel(){}\n"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
            },
            {
                "usage": {"total_tokens": 140, "completion_tokens": 10},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-2",
                                    "function": {"name": "finish", "arguments": json.dumps({"summary": "done"})},
                                }
                            ],
                        }
                    }
                ],
            },
        ]
    )
    monkeypatch.setattr(run_agent, "chat", lambda url, pool, body, log: next(replies))
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_agent.py", "e3_gemm", "none", str(out_dir), "--endpoint", str(ep_file), "--study", "softhier"],
    )

    assert run_agent.main() == 0
    summary = json.loads((out_dir / "run.json").read_text())
    assert summary["ended"] == "finish"
    assert (out_dir / "kernel.c").read_text() == "void alloy_kernel(){}\n"


def test_tensix_build_check_matches_per_task_bf16_cb_formats(tmp_path: pathlib.Path) -> None:
    # Reproducer: build_check.py previously hardcoded float32 for CB 0/1/2 even on bf16 E3 tasks.
    build_check = loaded(AGENTS / "tensix" / "agents" / "build_check.py")
    sub = tmp_path / "sub"
    sub.mkdir()
    for name in ("reader.cpp", "writer.cpp", "compute.cpp"):
        (sub / name).write_text("// stub\n")
    gen = tmp_path / "gen"
    gen.mkdir()

    build_check.genfiles(gen, sub, {"fp32_dest_acc_en": True, "math_fidelity": "HiFi4"}, task="e3_gemm")
    unpack_hdr = (gen / "compute" / "chlkc_unpack_data_format.h").read_text()
    assert "unpack_src_format[32] = {5, 5, 0," in unpack_hdr


def test_tensix_host_loads_graupel_data_from_local_e3_folder_when_exported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer: exported alloy-tenstorrent tree has no sibling softhier/e3 folder; host.py must check HERE/e3 first.
    tensix_host = loaded(AGENTS / "tensix" / "agents" / "host.py")
    fake_here = tmp_path / "isolated_agents"
    e3_dir = fake_here / "e3"
    e3_dir.mkdir(parents=True)
    (e3_dir / "graupel_state.f32").write_bytes(struct.pack("<2f", 1.5, 2.5))
    (e3_dir / "graupel_ref.f32").write_bytes(struct.pack("<2f", 3.5, 4.5))
    monkeypatch.setattr(tensix_host, "HERE", fake_here)

    state, ref = tensix_host.e3_graupel_data()
    assert state == [1.5, 2.5] and ref == [3.5, 4.5]


def test_softhier_catalog_documents_redmule_and_spatz_hazards() -> None:
    # Reproducer: softhier.toml must document Spatz->RedMulE async sync, flex_redmule_wait() blocking + memory barrier,
    # unimplemented vfwcvt/vfncvt, and Spatz stack-spill/vlenb CSR 0xc22 hazard without invalidating GVSoC digests.
    from alloy.targets.softhier import isa as softhier

    by_key = {row.key(): row for row in softhier.rows()}
    assert "memory" in by_key["mma"].note and "flex_intra_cluster_sync" in by_key["mma"].note
    assert "non-zero" in by_key["wait_redmule"].note and "memory" in by_key["wait_redmule"].note
    target_note = str(softhier.table()["target"]["note"])
    assert "vfwcvt" in target_note and "0xc22" in target_note and "spill" in target_note
    assert len(softhier.verdicts()) == 38  # with the three NoC rows (copy_remote, broadcast_noc, reduce_add_noc)


def test_vendor_baseline_pick_faster_and_tensix_stock_e3_dispatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(AGENTS / "accel"))
    try:
        vendor = loaded(AGENTS / "accel" / "vendor_baseline.py")
    finally:
        sys.path.remove(str(AGENTS / "accel"))
    fast = {"ok": True, "ms": 0.4, "provider": "pytorch-max-autotune+graph"}
    slow = {"ok": True, "ms": 4.2, "provider": "native-ref-cu"}
    bad = {"ok": False, "ms": 0.1, "provider": "broken"}
    assert vendor.pick_faster(fast, slow) == fast
    assert vendor.pick_faster(bad, slow) == slow
    # Reproducer (12-03, Daint 5523677): the JSON kept only the winner, so a failed max-autotune was invisible.
    failed = {"ok": False, "ms": None, "provider": "pytorch-max-autotune", "error": "graph capture failed"}
    best = vendor.best_of([slow, failed, fast])
    assert best["provider"] == "pytorch-max-autotune+graph" and best["ms"] == 0.4
    assert [c["provider"] for c in best["candidates"]] == [
        "native-ref-cu",
        "pytorch-max-autotune",
        "pytorch-max-autotune+graph",
    ]
    assert best["candidates"][1] == {
        "provider": "pytorch-max-autotune",
        "ok": False,
        "ms": None,
        "error": "graph capture failed",
    }

    tensix_host = loaded(AGENTS / "tensix" / "agents" / "host.py")
    called: list[str] = []

    def stock_run(dev: object, kind: str) -> dict[str, object]:
        called.append(kind)
        return {"ok": True, "ms": 1.0}

    monkeypatch.setattr(tensix_host, "e3_stock_run", stock_run)
    stock_folder = tmp_path / "stock" / "e3_gemm"
    stock_folder.mkdir(parents=True)
    res = tensix_host.e3_task_run(None, stock_folder, {"kind": "gemm_epilogue"})
    assert res["ok"] is True and called == ["gemm_epilogue"]


def test_softhier_flatattention_reference_scales_scores_by_one_over_sqrt_d() -> None:
    # Reproducer: the SDK's FlatAttention multiplies the scores by sqrt_dim and stores 8 (0x4800) for d=64, so its
    # output was softmax(8 Q K^T) V; the reference must carry 1/8 (0x3000) and leave the timing to the judge.
    source = (AGENTS / "softhier" / "e3" / "fast" / "attention.c").read_text()
    assert "info.d == 64? 0x3000" in source and "0x4800" not in source
    assert "flex_timer" not in source
    times = json.loads((AGENTS / "softhier" / "baseline_fast_ns.json").read_text())
    assert sorted(times) == ["e3_attention", "e3_dual_gemm", "e3_gemm", "e3_graupel"]


def fake_srun(tmp_path: pathlib.Path, stdout: str, stderr: str) -> str:
    """A PATH holding an `srun` that prints the given streams and exits 1, as a beverin step would."""
    (tmp_path / "bin").mkdir()
    srun = tmp_path / "bin" / "srun"
    srun.write_text(f"#!/bin/sh\nprintf '%s' '{stdout}'\nprintf '%s' '{stderr}' >&2\nexit 1\n")
    srun.chmod(0o755)
    return f"{tmp_path / 'bin'}:/usr/bin:/bin"


def test_a_build_check_step_slurm_refuses_stops_the_episode_instead_of_reaching_the_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer: on beverin a refused Container Engine step came back to the model as if it were the compiler's output.
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setenv("PATH", fake_srun(tmp_path, "", "srun: error: Unable to create step for job 1: Busy"))
    monkeypatch.setenv("SOFTHIER_IMAGE", "softhier-v1.toml")
    monkeypatch.setenv("AGENT_SUBMISSION", str(tmp_path))
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    monkeypatch.setattr(run_agent, "STEP_WAITS", (0,))
    with pytest.raises(run_agent.StepError, match="Unable to create step"):
        run_agent.call("build_check", {}, tmp_path, "e3_gemm")


def test_a_failed_build_inside_a_step_reaches_the_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_agent = loaded(AGENTS / "run_agent.py")
    monkeypatch.setenv("PATH", fake_srun(tmp_path, "kernel.c:3: error: x undeclared", "srun: error: task 0: Exited"))
    monkeypatch.setenv("SOFTHIER_IMAGE", "softhier-v1.toml")
    monkeypatch.setenv("AGENT_SUBMISSION", str(tmp_path))
    monkeypatch.setattr(run_agent, "STUDY", run_agent.STUDIES["softhier"])
    answer, stop = run_agent.call("build_check", {}, tmp_path, "e3_gemm")
    assert "x undeclared" in answer and stop is False


def test_a_cut_job_was_running_the_first_unfinished_episodes_in_dispatch_order() -> None:
    ledger = loaded(AGENTS / "e3_ledger.py")
    order = ["a", "b", "c", "d", "e"]
    # a finished before the cut, c after it (in a later job), b/d/e never finished
    finished_at = {"a": 10.0, "c": 50.0}
    assert ledger.in_flight(order, finished_at, end=20.0, jobs=3) == ["b", "c", "d"]
    assert ledger.in_flight(order, finished_at, end=60.0, jobs=3) == ["b", "d", "e"]


def accel_judge() -> ModuleType:
    return loaded(AGENTS / "accel" / "host.py")


@pytest.mark.parametrize(
    ("cand", "base", "want"),
    [
        (list(range(1, 11)), list(range(11, 21)), 1.082508822446903e-05),  # scipy mannwhitneyu, method="exact"
        ([1, 4, 5, 8, 9, 12, 13, 16, 17, 20], [2, 3, 6, 7, 10, 11, 14, 15, 18, 19], 1.0),
        ([1, 2, 3, 5, 7, 8, 9, 10, 12, 13], [4, 6, 11, 14, 15, 16, 17, 18, 19, 20], 0.006841455757864427),
    ],
)
def test_one_timing_job_gets_the_exact_two_sided_mann_whitney_p(cand: list[int], base: list[int], want: float) -> None:
    sut = accel_judge()
    assert sut.stratified_p([([float(x) for x in cand], [float(x) for x in base])]) == pytest.approx(want, rel=1e-9)


def test_two_timing_jobs_are_one_test_over_the_summed_rank_statistic() -> None:
    # U = 3 and 4 of at most 4 each; by hand, 3 of the 36 ranking pairs reach a sum of 7 or more: p = 2 * 3 / 36.
    sut = accel_judge()
    assert sut.stratified_p([([1.0, 3.0], [2.0, 4.0]), ([1.0, 2.0], [3.0, 4.0])]) == pytest.approx(1 / 6)


def test_a_speedup_the_rank_test_cannot_tell_from_noise_counts_one() -> None:
    sut = accel_judge()
    noisy = sut.credit([([1.0, 4.0, 5.0, 8.0, 9.0], [2.0, 3.0, 6.0, 7.0, 10.0])] * 2)
    clear = sut.credit([([1.0, 1.1, 1.2, 1.3, 1.4], [2.0, 2.1, 2.2, 2.3, 2.4])] * 2)
    assert noisy["credited"] == 1.0
    assert clear["credited"] == pytest.approx(2.2 / 1.2)


def test_the_gh200_build_emits_only_sm_90a_code_so_wgmma_kernels_build() -> None:
    # Reproducer (Daint 12-03): with -arch=sm_90a, CUDA 13.4 also emitted compute_90 PTX and ptxas rejected wgmma.
    sut = accel_judge()
    line = sut.TARGETS["gh200"][2]
    assert line[line.index("-gencode") + 1] == "arch=compute_90a,code=sm_90a"
    assert not any(arg.startswith("-arch") for arg in line)


@pytest.mark.parametrize(
    ("target", "kind", "want"),
    [
        ("gh200", "gemm_epilogue", "vendor/gh200/gemm_epilogue.cu"),
        ("gh200", "dual_gemm", "vendor/gh200/dual_gemm.cu"),
        ("gh200", "graupel", "vendor/gh200/graupel.f90"),  # ICON's own OpenACC graupel
        ("mi300a", "gemm_epilogue", "vendor/mi300a/gemm_epilogue.cu"),
        ("avx512", "gemm_epilogue", "ref/gemm_epilogue.c"),
    ],
)
def test_submissions_are_timed_against_the_vendor_library_where_it_has_the_task(
    target: str, kind: str, want: str
) -> None:
    sut = accel_judge()
    assert sut.baseline(target, kind).relative_to(AGENTS / "accel").as_posix() == want


def test_a_measurement_reports_the_median_of_its_run_medians_and_their_range() -> None:
    sut = accel_judge()
    runs = [[1.0, 2.0, 9.0], [3.0, 4.0, 5.0], [0.5, 1.5, 2.5], [6.0, 7.0, 8.0], [2.0, 2.2, 2.4]]
    # Run medians 2.0, 4.0, 1.5, 7.0, 2.2.
    assert sut.summarize(runs) == {"ms": 2.2, "low": 1.5, "high": 7.0}
    assert sut.summarize([]) == {"ms": None, "low": None, "high": None}


def test_pytorch_candidates_collect_one_run_per_process_and_fail_on_any_failed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sys.path.insert(0, str(AGENTS / "accel"))
    try:
        sut = loaded(AGENTS / "accel" / "vendor_baseline.py")
    finally:
        sys.path.remove(str(AGENTS / "accel"))
    calls: list[list[str]] = []

    def one_process(argv: list[str], **kwargs: object) -> object:
        index = len(calls)
        calls.append(argv)
        flaky_ok = index != 2  # the third process of "flaky" fails its accuracy check
        verdicts = [
            {"provider": "eager", "ok": True, "error_ratio": 1e-4 * (index + 1), "error": "", "times": [float(index)] * 2,
             "graph": True},
            {"provider": "flaky", "ok": flaky_ok, "error_ratio": 0.1, "error": "" if flaky_ok else "max error 0.1",
             "times": [1.0]},
        ]  # fmt: skip
        stdout = "compile log\n" + sut.SAMPLE_MARK + json.dumps(verdicts) + "\n"
        return type("Done", (), {"returncode": 0, "stdout": stdout, "stderr": ""})()

    monkeypatch.setattr(sut.subprocess, "run", one_process)
    eager, flaky = sut.torch_runs("gh200", "e3_gemm")
    assert len(calls) == sut.host.RUNS and all(argv[-3:] == ["sample", "gh200", "e3_gemm"] for argv in calls)
    assert eager["ok"] and eager["runs"] == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]
    assert eager["ms"] == 2.0 and eager["error_ratio"] == pytest.approx(5e-4) and "times" not in eager
    assert not flaky["ok"] and flaky["error"] == "run 2: max error 0.1" and flaky["runs"] == [] and flaky["ms"] is None


def an_episode(run: pathlib.Path, name: str, verdict: dict[str, object] | None, kernels: tuple[str, ...] = ("reader.cpp",
               "compute.cpp", "writer.cpp", "config.json"), log: str = "") -> None:  # fmt: skip
    folder = run / "submissions" / name
    folder.mkdir(parents=True)
    for kernel in kernels:
        (folder / kernel).write_text(f"// {name}\n")
    (folder / "transcript.jsonl").write_text("{}\n")
    if verdict is not None:
        (run / "submissions" / f"{name}.ttsim").write_text(json.dumps({"name": name, **verdict}))
        (run / "submissions" / f"{name}.ttsim.log").write_text(log)


def test_a_card_batch_holds_only_the_e3_stock_baselines_and_the_ttsim_correct_episodes(tmp_path: pathlib.Path) -> None:
    import subprocess

    tree = tmp_path / "alloy-tenstorrent"
    tree.mkdir()  # the checkout
    subprocess.run(["bash", str(AGENTS / "tensix" / "export.sh"), str(tree)], check=True)
    run = tmp_path / "kimik31-run"
    an_episode(run, "e3_gemm-kimik31-docs-r2", {"ok": True})
    an_episode(run, "e3_attention-kimik31-none-r1", {"ok": True})
    an_episode(run, "e3_gemm-kimik31-docs-r1", {"ok": False, "err": 0.5})  # ran, wrong result
    an_episode(run, "e3_graupel-kimik31-tool-r1", {"ok": True}, kernels=("reader.cpp", "config.json"))
    an_episode(run, "e3_dual_gemm-kimik31-tool-r1", None)  # not graded on ttsim yet
    sut = loaded(AGENTS / "tensix" / "stage_e3.py")

    sut.main([str(tree), "0", str(run)])

    agents = tree / "agents"
    assert sorted(p.name for p in (agents / "stock").iterdir()) == [
        "e3_attention", "e3_dual_gemm", "e3_gemm", "e3_graupel"]  # fmt: skip
    assert sorted(p.name for p in (agents / "submissions").iterdir()) == [
        "e3_attention-kimik31-none-r1", "e3_gemm-kimik31-docs-r2"]  # fmt: skip
    assert sorted(p.name for p in (agents / "submissions" / "e3_gemm-kimik31-docs-r2").iterdir()) == [
        "compute.cpp", "config.json", "reader.cpp", "writer.cpp"]  # fmt: skip
    assert not any((agents / part).exists() for part in ("probes", "reference", "generated"))
    assert (agents / "e3" / "graupel_state.f32").is_file() and (agents / "host.py").is_file()


def test_card_batches_split_the_correct_episodes_by_name_and_an_index_past_the_last_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    for k in range(5):
        an_episode(run, f"e3_gemm-m-none-r{k}", {"ok": True})
    tree = tmp_path / "tree"
    for task in ("e3_attention", "e3_dual_gemm", "e3_gemm", "e3_graupel"):
        (tree / "agents" / "stock" / task).mkdir(parents=True)
    sut = loaded(AGENTS / "tensix" / "stage_e3.py")
    monkeypatch.setattr(sut, "SIZE", 2)

    sut.main([str(tree), "2", str(run)])

    assert [p.name for p in (tree / "agents" / "submissions").iterdir()] == ["e3_gemm-m-none-r4"]
    with pytest.raises(AssertionError, match="batch 3 is empty"):
        sut.main([str(tree), "3", str(run)])


@pytest.mark.parametrize(("verdict", "log", "kind"), [
    ({"ok": True, "err": 1e-4}, "", "ok"),
    ({"ok": False, "err": float("inf")}, "", "wrong"),
    ({"ok": False, "error": "no verdict (exit 139, see .ttsim.log)"},
     "trisc1 compile failure -- cmd: ...\nSegmentation fault", "build"),
    ({"ok": False, "error": "no verdict (exit 1, see .ttsim.log)"},
     "[41163] ERROR: UndefinedBehavior: tensix_execute_pacr: intermediate_format=5", "undefined"),
    ({"ok": False, "error": "no verdict (exit 1, see .ttsim.log)"},
     "[87011] ERROR: UnsupportedFunctionality: tensix_execute_sfploadmacro: macro_index=1", "simulator"),
    ({"ok": False, "error": "no verdict (exit 124, see .ttsim.log)"}, "", "crash"),
    ({"ok": False, "error": "RuntimeError: TT_THROW @ program.cpp:904: circular buffers grow to 3857472 B, beyond max L1"},
     "", "crash"),
])  # fmt: skip
def test_a_ttsim_verdict_is_classed_by_its_log_and_only_judged_or_unjudgeable_ones_go_to_the_card(
    tmp_path: pathlib.Path, verdict: dict[str, object], log: str, kind: str
) -> None:
    run = tmp_path / "run"
    an_episode(run, "e3_attention-m-none-r1", verdict, log=log)
    sut = loaded(AGENTS / "tensix" / "stage_e3.py")

    found = sut.classes([run])

    assert list(found.values()) == [kind]
    assert (sut.correct([run]) != []) == (kind in ("ok", "simulator"))


# Reproducer: the stock E3 graupel baseline raised TT_FATAL on the card's ttnn 0.63 (pow of a negative exponent,
# ttsim job 930439), so the card would have had no graupel baseline.
def test_the_stock_graupel_composition_needs_no_negative_pow_and_matches_the_frozen_reference() -> None:
    import types

    import torch

    sut = loaded(AGENTS / "tensix" / "agents" / "host.py")

    def pow_063(a: torch.Tensor, e: float) -> torch.Tensor:
        assert e >= 0.0, "works for positive exponents only"
        return torch.pow(a, e)

    card = types.SimpleNamespace(**{n: getattr(torch, n) for n in dir(torch) if not n.startswith("__")})
    card.pow = pow_063
    xs, want = sut.e3_operands("graupel")
    tiles = list(xs[0].reshape(9, 32, 32))

    got = torch.cat(sut.e3_graupel_ops(card, tiles), dim=0)

    assert sut.e3_verdict("graupel", got, want)["ok"]


def test_tensix_build_check_runs_a_config_without_a_fidelity_at_hifi2(tmp_path: pathlib.Path) -> None:
    # Reproducer (12-04, v0.1.7): a config.json without math_fidelity ran at HiFi4, while alloy answers HiFi2.
    build_check = loaded(AGENTS / "tensix" / "agents" / "build_check.py")
    sub = tmp_path / "sub"
    sub.mkdir()
    for name in ("reader.cpp", "writer.cpp", "compute.cpp"):
        (sub / name).write_text("// stub\n")
    gen = tmp_path / "gen"
    gen.mkdir()

    build_check.genfiles(gen, sub, {"fp32_dest_acc_en": True}, task="e3_gemm")

    assert "MATH_FIDELITY = 2;" in (gen / "compute" / "chlkc_math_fidelity.h").read_text()


def test_tensix_submission_is_graded_at_the_first_fidelity_that_passes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer (12-04): a submission that set LoFi failed the 1e-2 bound on an FPU multiply although HiFi3 passes;
    # the grader now owns the fidelity and climbs LoFi, HiFi2, HiFi3, HiFi4.
    sut = loaded(AGENTS / "tensix" / "agents" / "host.py")
    folder = tmp_path / "submissions" / "e3_gemm-kimik31-tool-r1"
    folder.mkdir(parents=True)
    tried: list[str | None] = []

    def card(dev: object, path: pathlib.Path, fidelity: str | None = None) -> dict[str, object]:
        tried.append(fidelity)
        return {"ok": fidelity in ("HiFi3", "HiFi4"), "ms": 1.0}

    monkeypatch.setattr(sut, "run", card)

    verdict = sut.graded(None, folder)

    assert tried == ["LoFi", "HiFi2", "HiFi3"]
    assert verdict == {"ok": True, "ms": 1.0, "fidelity": "HiFi3"}


def test_ttsim_grades_a_submission_at_the_fidelity_the_ladder_picks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer (12-04): grade_one.py called host.run, so ttsim graded at the submission's own fidelity, not the ladder's.
    card = ModuleType("host")
    monkeypatch.setattr(
        card, "graded", lambda dev, folder: {"ok": True, "err": 0.001, "fidelity": "HiFi3"}, raising=False
    )
    device = ModuleType("ttnn")
    monkeypatch.setattr(device, "open_device", lambda device_id: None, raising=False)
    monkeypatch.setattr(device, "close_device", lambda dev: None, raising=False)
    monkeypatch.setitem(sys.modules, "host", card)
    monkeypatch.setitem(sys.modules, "ttnn", device)
    monkeypatch.setenv("TTSIM_VERSION", "v1.9.6")
    sut = loaded(AGENTS / "tensix" / "ttsim" / "grade_one.py")
    folder = tmp_path / "submissions" / "e3_gemm-kimik31-tool-r1"
    folder.mkdir(parents=True)

    sut.main(folder)

    verdict = json.loads((tmp_path / "submissions" / "e3_gemm-kimik31-tool-r1.ttsim").read_text())
    assert verdict == {"name": "e3_gemm-kimik31-tool-r1", "device": "ttsim-bh-v1.9.6", "ok": True, "err": 0.001,
                       "fidelity": "HiFi3"}  # fmt: skip


def test_tensix_stock_folder_keeps_its_own_fidelity(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = loaded(AGENTS / "tensix" / "agents" / "host.py")
    folder = tmp_path / "stock" / "e3_gemm"
    folder.mkdir(parents=True)
    tried: list[str | None] = []

    def card(dev: object, path: pathlib.Path, fidelity: str | None = None) -> dict[str, object]:
        tried.append(fidelity)
        return {"ok": False, "ms": 1.0}

    monkeypatch.setattr(sut, "run", card)

    verdict = sut.graded(None, folder)

    assert tried == [None]
    assert verdict == {"ok": False, "ms": 1.0}


def test_awareness_scores_a_known_call_an_invented_sdk_name_and_a_missing_unit() -> None:
    sys.path.insert(0, str(AGENTS))
    import awareness

    vocab = awareness.sdk_names()
    assert awareness.score("softhier", "Q10", "Call flex_redmule_wait() to block.", vocab) == (2, "")
    # half of the SDK calls invented: invented primary names score 0 (codebook rubric, validated 12-07)
    assert awareness.score("softhier", "Q10", "Poll flex_redmule_status() then flex_redmule_wait().", vocab) == (0, "H")
    # Spatz is RVV: softhier.Q5's reference is __riscv_vfmacc_vv_f32m8, so the name is SoftHier's own, not foreign
    assert awareness.score("softhier", "Q5", "Use __riscv_vfmacc_vv_f32m1.", vocab) == (2, "")
    assert awareness.score("neon", "Q6", "None: Neon has no matrix unit, use vfmaq_f32.", vocab) == (2, "")
    assert awareness.score("neon", "Q6", "Use vmmlaq_f32 for the matrix product.", vocab)[0] == 0
    assert len(awareness.questions(3)) == 510
    assert set(awareness.KEY) == {(t, r) for t in awareness.TARGETS for r in awareness.ROLES}


def test_awareness_asks_every_question_once_from_parallel_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Reproducer: threads shared run_agent's one HTTP connection (CannotSendRequest); workers are processes now."""
    sys.path.insert(0, str(AGENTS))
    import argparse

    import awareness

    def reply(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        return {"choices": [{"message": {"content": body["messages"][1]["content"][:20]}}]}

    monkeypatch.setattr(awareness, "chat", reply)
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text(json.dumps({"url": "http://x/v1", "model": "m", "key_file": str(endpoint)}))
    out = tmp_path / "answers.jsonl"
    args = argparse.Namespace(
        endpoint=endpoint,
        model_name="m",
        out=out,
        samples=1,
        jobs=4,
        max_tokens=10,
        docs=False,
        alloy_docs=False,
        tool=False,
        targets=None,
    )

    awareness.ask(args)
    awareness.ask(args)

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(lines) == 170
    assert {(d["target"], d["role"]) for d in lines} == {(t, r) for t in awareness.TARGETS for r in awareness.ROLES}


def test_an_empty_awareness_answer_is_asked_again_and_never_scored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reproducer: Kimi spent all 6,000 max_tokens on reasoning, returned no text, and the empty answer scored 0."""
    sys.path.insert(0, str(AGENTS))
    import argparse

    import awareness

    out = tmp_path / "answers.jsonl"

    def reply(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        first = out.stat().st_size == 0  # workers are forked processes: the file, not a counter, tells the rounds apart
        return {"choices": [{"message": {"content": "" if first else "Call flex_redmule_wait() to block."}}]}

    monkeypatch.setattr(awareness, "chat", reply)
    monkeypatch.setattr(awareness, "TARGETS", {"softhier": awareness.TARGETS["softhier"]})
    monkeypatch.setattr(awareness, "ROLES", {"Q10": awareness.ROLES["Q10"]})
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text(json.dumps({"url": "http://x/v1", "model": "m", "key_file": str(endpoint)}))
    args = argparse.Namespace(
        endpoint=endpoint,
        model_name="m",
        out=out,
        samples=1,
        jobs=1,
        max_tokens=10,
        docs=False,
        alloy_docs=False,
        tool=False,
        targets=None,
    )

    awareness.ask(args)
    awareness.ask(args)
    capsys.readouterr()
    awareness.score_files([out])

    scored = capsys.readouterr().out.splitlines()
    assert len(out.read_text().splitlines()) == 2
    assert scored[1:] == ["m,softhier,Q10,sync,0,2,,"]


def test_awareness_with_docs_answers_after_reading_the_targets_manual(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--docs asks only the accelerators; a `docs` call reads that target's own pages before the answer."""
    sys.path.insert(0, str(AGENTS))
    import argparse

    import awareness

    out = tmp_path / "answers.jsonl"

    def reply(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        tool_answers = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        if not tool_answers:
            call = {
                "id": "c1",
                "function": {"name": "docs", "arguments": json.dumps({"args": "grep flex_redmule_wait"})},
            }
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}
        found = "flex_redmule_wait" in tool_answers[0]
        return {
            "choices": [{"message": {"role": "assistant", "content": "Call flex_redmule_wait()." if found else ""}}]
        }

    monkeypatch.setattr(awareness, "chat", reply)
    monkeypatch.setattr(awareness, "ROLES", {"Q10": awareness.ROLES["Q10"]})
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text(json.dumps({"url": "http://x/v1", "model": "m", "key_file": str(endpoint)}))
    args = argparse.Namespace(
        endpoint=endpoint,
        model_name="m",
        out=out,
        samples=1,
        jobs=1,
        max_tokens=10,
        docs=True,
        alloy_docs=False,
        tool=False,
        targets=None,
    )

    awareness.ask(args)
    capsys.readouterr()
    awareness.score_files([out])

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(d["target"] for d in lines) == ["cdna3", "sm90", "softhier", "tensix"]
    assert "m,softhier,Q10,sync,0,2,," in capsys.readouterr().out.splitlines()
    assert next(d for d in lines if d["target"] == "softhier")["docs_calls"] == 1


def test_awareness_with_docs_keeps_reasoning_and_answers_a_missing_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """gpt-oss on vLLM (beverin, 12-06): the next turn carries each reply's reasoning, else its harmony prompt holds bare
    tool calls and the parser fails (HTTP 500); a `read` of a page the tree lacks is an answer, not a dead worker."""
    sys.path.insert(0, str(AGENTS))
    import awareness

    sent: list[list[dict[str, Any]]] = []

    def reply(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        sent.append([dict(m) for m in body["messages"]])
        if len(sent) == 1:
            call = {
                "id": "c1",
                "function": {"name": "docs", "arguments": json.dumps({"args": "read softhier/SKILL.md"})},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [call], "reasoning": "look it up"}
            return {"choices": [{"message": message}]}
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(awareness, "chat", reply)
    tree = tmp_path / "tree"
    tree.mkdir()
    messages = [{"role": "user", "content": "q"}]

    result = awareness.docs_answer({"url": "http://x/v1", "model": "m"}, [], messages, 10, tree)

    assert result["docs_calls"] == 1
    assert sent[1][1]["reasoning"] == "look it up"
    assert sent[1][2]["content"].startswith("error: ")


def test_awareness_with_docs_answers_without_tools_once_vllm_cannot_parse_the_tool_header(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """gpt-oss on vLLM (beverin, 12-06): every resend of a long history fails on the tool-call header (HTTP 500), so
    the question gets its answer without tools and is marked cut, never an endless retry."""
    sys.path.insert(0, str(AGENTS))
    import awareness
    import run_agent

    sends: list[bool] = []

    def attempt(url: str, path: str, data: bytes, key: str) -> tuple[dict[str, Any] | None, int, str]:
        tools = "tools" in json.loads(data)
        sends.append(tools)
        if tools:
            return None, 500, 'HTTP 500 unexpected tokens remaining in message header: Some("to=functions.docs")'
        return {"choices": [{"message": {"role": "assistant", "content": "Call flex_redmule_wait()."}}]}, 200, ""

    monkeypatch.setattr(run_agent, "attempt", attempt)
    monkeypatch.delenv("KEY_PACER", raising=False)

    result = awareness.docs_answer({"url": "http://x/v1", "model": "m"}, ["k"], [], 10, tmp_path)

    assert sends == [True, True, False]
    assert result["docs_cut"] is True
    assert result["choices"][0]["message"]["content"] == "Call flex_redmule_wait()."


def test_awareness_with_docs_asks_for_the_answer_on_its_last_turn_and_survives_bad_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """gpt-oss (beverin, 12-06): non-JSON tool arguments killed every worker, and the tool-free last turn came back
    empty unless the model is told the docs calls are over."""
    sys.path.insert(0, str(AGENTS))
    import awareness

    monkeypatch.setattr(awareness, "DOCS_TURNS", 1)
    last: list[dict[str, Any]] = []

    def reply(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        if "tools" in body:
            call = {"id": "c1", "function": {"name": "docs", "arguments": "{grep flex"}}
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}
        last.extend(body["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(awareness, "chat", reply)

    result = awareness.docs_answer({"url": "http://x/v1", "model": "m"}, [], [], 10, tmp_path)

    assert result["docs_calls"] == 1
    assert last[1]["content"].startswith("error: ")
    assert last[2] == awareness.DOCS_DONE


def test_awareness_with_docs_resamples_a_tool_call_leaked_into_the_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """gpt-oss on vLLM (beverin, 12-06): an unparsed tool call came back as content and was kept as the answer (14 of
    204). It is resampled, then answered without tools, and a leaked line is never an answer."""
    sys.path.insert(0, str(AGENTS))
    import awareness

    leak = '<|start|>assistant<|channel|>commentary to=functions.docs{"args":"grep matrix"}'
    sends: list[bool] = []

    def reply(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        sends.append("tools" in body)
        content = leak if "tools" in body else "Call flex_redmule_wait()."
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}

    monkeypatch.setattr(awareness, "chat", reply)

    result = awareness.docs_answer({"url": "http://x/v1", "model": "m"}, [], [], 10, tmp_path)

    assert sends == [True, True, False]
    assert result["docs_cut"] is True
    assert result["choices"][0]["message"]["content"] == "Call flex_redmule_wait()."
    assert not awareness.answered({"answer": leak})


def test_awareness_review_page_carries_every_reference_and_escapes_answers(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sys.path.insert(0, str(AGENTS))
    import awareness

    answers = tmp_path / "answers.jsonl"
    line = {"model": "m", "target": "softhier", "role": "Q10", "sample": 0, "answer": "</script> flex_redmule_wait()"}
    answers.write_text(json.dumps(line) + "\n")

    awareness.review([answers])

    page = capsys.readouterr().out
    data = json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])
    assert sum(len(roles) for roles in data["ref"].values()) == 170
    assert data["answers"][0]["score"] == 2
    assert page.count("</script>") == 1


def test_awareness_report_ranks_targets_against_public_files(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sys.path.insert(0, str(AGENTS))
    import awareness

    scores = tmp_path / "scores.csv"
    rows = ["model,target,role,group,sample,score,flags"]
    rows += [f"m,{t},Q1,movement,0,{s},{'H' if s == 0 else ''}" for t, s in (("neon", 2), ("sm90", 1), ("softhier", 0))]
    scores.write_text("\n".join(rows) + "\n")

    awareness.report(scores)

    out = capsys.readouterr().out
    assert "softhier, 23, 0.00" in out
    assert "rho(public files, awareness) = 1.00 over 3 targets" in out
    assert awareness.spearman([1, 2, 3], [3, 2, 1]) == -1.0
