# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Alloy adapter's inner tier without a judge: a pick is delivered only when the judge grades it correct and no
slower than the plain program, a GPU stub's time is read from either profile, and a rendered library asks for the scratch its entry carves transients from."""

import dataclasses
import json
import pathlib
from collections.abc import Sequence
from types import SimpleNamespace
from typing import cast

import pytest
import yaml
from hpcagent_bench.categories import Language, Preset, SourceMode
from hpcagent_bench.harness.envelope import Submission
from hpcagent_bench.harness.judge_wire import ScorePreview
from hpcagent_bench.harness.profile_wire import DeviceTraceReport, LinuxperfReport, ProfileAnswer
from hpcagent_bench.harness.task import Task
from hpcagent_bench.precision import Precision
from hpcagent_bench.spec import BenchSpec

from alloy import api, gpu, gpu_build, machine
from alloy.gpu_build import GpuCandidate, GpuCompiler
from alloy.hb_plugin import adapter, episode
from alloy.hb_plugin.adapter import (
    fast_size,
    graded,
    graded_pick,
    pipeline_sdfg,
    rendered,
    stub_time,
)
from alloy.hb_plugin.episode import Outcome


@dataclasses.dataclass(frozen=True, slots=True)
class Fake:
    name: str


def always() -> bool:
    return True


def test_a_pick_is_compared_to_the_plain_programs_grade_when_it_is_given_without_grading_it_again() -> None:
    judge = Judge({"pick": (True, 2.0)})  # grading "base" would raise KeyError
    plain_grade = ScorePreview(correct=True, speedup=1.5, native_ns=1, baseline_ns=1, baseline="c", speedups={})

    sut = graded_pick(judge, {"r": Fake("pick")}, {"r": Fake("ref")}, library_of, lambda: BASE, "k", plain_grade)  # pyright: ignore[reportArgumentType] -- test double

    assert sut is Outcome.KEPT


def test_a_cpu_stub_time_is_the_elapsed_time_of_the_graded_thread_count() -> None:
    configs = [{"threads": 1, "elapsed_ns": 900}, {"threads": 8, "elapsed_ns": 200}]
    answer = ProfileAnswer.model_construct(root=LinuxperfReport.model_construct(configs=configs))

    assert stub_time(answer) == 200.0


def test_a_gpu_stub_time_is_the_device_time_per_repetition() -> None:
    answer = ProfileAnswer.model_construct(root=DeviceTraceReport.model_construct(device_ns_per_rep=1234.5))

    assert stub_time(answer) == 1234.5


def test_a_profile_without_a_time_is_refused() -> None:
    answer = ProfileAnswer.model_construct(root=LinuxperfReport.model_construct(configs=[]))

    with pytest.raises(ValueError, match="no stub time"):
        stub_time(answer)


#: A bare fuzzed run, seeded or not, anchors at XL.
FUZZED_XL = (("fuzzed", Preset.M), ("fuzzed:42", Preset.M))


FAST_SIZES = [("XL", Preset.M), ("L+fuzz", Preset.M), ("M", None), ("S", None), *FUZZED_XL, ("M+fuzz:7", None)]


@pytest.mark.parametrize(("token", "size"), FAST_SIZES)
def test_a_stub_is_timed_at_the_fast_size_only_where_the_run_is_larger(token: str, size: Preset | None) -> None:
    assert fast_size(token) is size


def as_source(code: str, link: Sequence[str]) -> Submission:
    return Submission(language=Language.CPP, source=code)


def test_a_library_whose_entry_keeps_a_transient_asks_for_its_scratch() -> None:
    spec = BenchSpec.load("atax")  # tmp = A @ x is an M-vector between the two products
    sdfg = pipeline_sdfg(spec, "canon_cpu", Precision.FP64)

    sut = rendered(Task("atax", SourceMode.ANY, Language.CPP), spec, sdfg, as_source)

    assert sut.workspace_bytes == "8*M + 64"


def test_a_library_without_transients_asks_for_no_scratch() -> None:
    spec = BenchSpec.load("tsvc_2_vpv")
    sdfg = pipeline_sdfg(spec, "canon_cpu", Precision.FP64)

    sut = rendered(Task("tsvc_2_vpv", SourceMode.ANY, Language.CPP), spec, sdfg, as_source)

    assert sut.workspace_bytes is None


@dataclasses.dataclass
class Judge:
    """Scores from a table; ``None`` is a judge that does not answer."""

    scores: dict[str, tuple[bool, float] | None]

    def score(self, submission: Submission, kernel: str) -> ScorePreview:
        answer = self.scores[submission.source]  # pyright: ignore[reportArgumentType] -- test double
        if answer is None:
            raise OSError("no answer")
        correct, speedup = answer
        return ScorePreview(correct=correct, speedup=speedup, native_ns=1, baseline_ns=1, baseline="c", speedups={})


PICK = Submission(language=Language.C, source="pick")
BASE = Submission(language=Language.C, source="base")


PICK_CASES: list[tuple[dict[str, tuple[bool, float] | None], Outcome]] = [
    ({"pick": (True, 2.0), "base": (True, 1.0)}, Outcome.KEPT),
    ({"pick": (True, 0.5), "base": (True, 1.0)}, Outcome.SLOWER),
    ({"pick": (False, 9.0), "base": (True, 1.0)}, Outcome.WRONG),
    ({"pick": None, "base": (True, 1.0)}, Outcome.NOT_GRADED),
    ({"pick": (True, 2.0), "base": None}, Outcome.NOT_GRADED),
    ({"pick": (True, 0.5), "base": (False, 1.0)}, Outcome.KEPT),
]


@pytest.mark.parametrize(("scores", "expected"), PICK_CASES)
def test_a_pick_replaces_the_references_only_when_it_is_correct_and_no_slower(
    scores: dict[str, tuple[bool, float] | None], expected: Outcome
) -> None:
    judge = Judge(scores)

    assert graded(judge, lambda: PICK, lambda: BASE, "k") is expected  # pyright: ignore[reportArgumentType] -- test double


def test_the_pick_is_graded_before_the_baseline_overwrites_the_library_they_share() -> None:
    shared = Submission(language=Language.C, source="unbuilt")

    def build(source: str) -> Submission:
        shared.source = source
        return shared

    judge = Judge({"pick": (True, 2.0), "base": (True, 1.0)})

    assert graded(judge, lambda: build("pick"), lambda: build("base"), "k") is Outcome.KEPT  # pyright: ignore[reportArgumentType] -- test double


def test_a_pick_that_does_not_build_raises_instead_of_reading_as_slower() -> None:
    def broken() -> Submission:
        raise RuntimeError("the linker failed")

    with pytest.raises(RuntimeError, match="the linker failed"):
        graded(Judge({}), broken, lambda: BASE, "k")  # pyright: ignore[reportArgumentType] -- test double


PROFILE_CASES = [((True, 0.53), Outcome.SLOWER), ((True, 2.0), Outcome.KEPT)]


@pytest.mark.parametrize(("pick", "expected"), PROFILE_CASES)
def test_profile_delivers_its_stub_timed_pick_only_when_the_judge_grades_it_no_slower(
    pick: tuple[bool, float], expected: Outcome
) -> None:
    """A stub is timed at the fast size while the graded run is larger: a pick slower than the references at the graded
    size falls back to the baseline."""
    judge = Judge({"pick": pick, "base": (True, 1.0)})

    def build(selection: dict[str, Fake]) -> Submission:
        return Submission(language=Language.C, source=selection["r"].name)

    sut = graded_pick(judge, {"r": Fake("pick")}, {"r": Fake("ref")}, build, lambda: BASE, "k")  # pyright: ignore[reportArgumentType] -- test double

    assert sut is expected


PLAIN_CASES = [((True, 1.2), Outcome.SLOWER), ((True, 2.0), Outcome.KEPT)]


def library_of(selection: dict[str, Fake]) -> Submission:
    return Submission(language=Language.C, source=selection["r"].name)


@pytest.mark.parametrize(("pick", "expected"), PLAIN_CASES)
def test_a_pick_is_delivered_only_when_no_slower_than_the_plain_program(
    pick: tuple[bool, float], expected: Outcome
) -> None:
    """The per-scope references build at the strict level, slower than the plain program alloy_none delivers: a
    pick that beats them must still be no slower than the plain program, otherwise the plain program is delivered."""
    judge = Judge({"pick": pick, "ref": (True, 1.0), "base": (True, 1.5)})

    sut = graded_pick(judge, {"r": Fake("pick")}, {"r": Fake("ref")}, library_of, lambda: BASE, "k")  # pyright: ignore[reportArgumentType] -- test double

    assert sut is expected


def test_a_pick_of_every_reference_delivers_the_plain_program_ungraded() -> None:
    judge = Judge({})

    assert graded_pick(judge, {"r": Fake("ref")}, {"r": Fake("ref")}, library_of, lambda: BASE, "k") is Outcome.NO_PICK  # pyright: ignore[reportArgumentType] -- test double


def test_a_run_ranks_at_the_sizes_its_preset_grades_and_a_fuzzed_run_at_its_anchor() -> None:
    spec = cast(BenchSpec, SimpleNamespace(parameters={"S": {"N": 64, "dx": 0.5}, "L": {"N": 4096}}))

    assert adapter.running_sizes(spec, "S") == {"N": 64}, "a float parameter is no size"
    assert adapter.running_sizes(spec, "L+fuzz") == {"N": 4096}


def test_the_ci_stub_waits_on_the_speculative_route_as_long_as_the_tool_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    from hpcagent_bench.harness.tools import JudgeClient

    from alloy.hb_plugin.tools.alloy import SWEEP_TIMEOUT_S
    from alloy.hb_plugin.tuners import AlloyToolStub

    timeouts: list[float] = []
    (tmp_path / "Makefile").write_text("all:\n\ttouch lib.so\n")

    def exchange(self: JudgeClient, req: object) -> bytes:
        timeouts.append(self.timeout)
        return json.dumps({"result": {"folder": str(tmp_path), "builds": "lib.so", "workspace_bytes": "0"}}).encode()

    monkeypatch.setattr(JudgeClient, "exchange", exchange)

    sut = AlloyToolStub("alloy_stub").tune(Task("k", SourceMode.ANY, Language.C), "canon_cpu")

    assert timeouts == [SWEEP_TIMEOUT_S]
    assert sut.library == str(tmp_path / "lib.so"), "the stub makes the library from the answer, as an agent would"


def test_a_grade_slower_than_one_judge_call_is_still_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A large kernel's ``/score`` can outlast an ordinary judge call (300 s), so ``judge_client`` uses the terminal
    timeout."""
    from hpcagent_agent.tools import http_json

    monkeypatch.setenv("JUDGE_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv(http_json.UPSTREAM_TIMEOUT_ENV, "5400")

    sut = adapter.judge_client()

    assert sut.timeout == http_json.terminal_timeout() and sut.timeout > 5400


def test_the_judge_client_calls_the_workers_own_judge_when_the_run_lists_several(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HPCAGENT_BENCH_JUDGE_URLS", "http://judge-0:8000,http://judge-1:8000")
    monkeypatch.setenv("JUDGE_URL", "http://judge-1:8000")

    sut = adapter.judge_client()

    assert sut.base_url == "http://judge-1:8000"


def test_a_gpu_column_extends_only_the_pipeline_that_hands_a_tuner_its_offloaded_program() -> None:
    plugin = yaml.safe_load((pathlib.Path(adapter.__file__).parent / "plugin.yaml").read_text())

    for flavor in ("alloy_profile", "alloy_speculative"):
        gpu_columns = [column for column in plugin["flavors"][flavor]["extends"] if "_gpu_" in column]
        assert gpu_columns == ["dace_gpu_canon"]


def test_a_gpu_episode_records_each_maps_block_or_the_pipelines_with_its_reason() -> None:
    shapes = {1: (32, 8, 1), 0: (256, 1, 1)}

    sut = adapter.gpu_scopes(shapes, True, "profiled")
    fallback = adapter.gpu_scopes(shapes, False, "graded wrong")

    assert [(s.symbol, s.chosen, s.axes) for s in sut] == [
        ("map0", "256,1,1", {"block": "256,1,1"}),
        ("map1", "32,8,1", {"block": "32,8,1"}),
    ]
    assert [(s.chosen, s.note, s.axes) for s in fallback] == [("none", "graded wrong", {})] * 2
    assert [s.symbol for s in adapter.gpu_scopes({}, False, "no maps")] == ["program"]


def test_a_speculative_gpu_episode_whose_shapes_fail_records_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    kept: list[tuple[int, object]] = []
    task = Task("tsvc_2_vpv", SourceMode.ANY, Language.CUDA, image="nvidia")

    def no_report(*_: object) -> object:
        raise RuntimeError("no compiler report")

    monkeypatch.setattr(gpu, "speculate", no_report)
    monkeypatch.setattr(machine, "native_arch", lambda dialect: "8.9")
    monkeypatch.setattr(adapter, "device_submission", lambda *args: BASE)

    sut = adapter.speculative_gpu(task, "canon_gpu", lambda schema, data: kept.append((schema, data)))  # type: ignore[arg-type,return-value]

    assert sut is BASE
    ((schema, data),) = kept
    assert isinstance(data, dict) and (schema, data["mode"]) == (episode.SCHEMA, "gpu-speculative")
    assert data["scopes"] == [
        {"symbol": "program", "reference": "pipeline", "chosen": "none", "note": "dropped: no compiler report",
         "axes": {}, "search": None}
    ]  # fmt: skip


def test_a_gpu_form_calling_a_catalog_library_is_submitted_as_the_library_built_in_the_episode_folder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge links a source pair's libraries only on a ``startup.load`` request, which Alloy's setups refuse, and
    takes a submitted library only from the episode's folder; so a form calling hipBLAS ships as the library built
    there with ``-lhipblas``."""
    form = SimpleNamespace(code="host", device_code="device", libraries=("hipblas",), workspace_bytes="0")
    monkeypatch.setattr(adapter, "render_canonical", lambda *args: form)
    monkeypatch.setattr(adapter, "gpu_arch", lambda dialect: "gfx90a")
    built: list[tuple[str, pathlib.Path, tuple[str, ...]]] = []

    def build(
        compilers: dict[str, GpuCompiler],
        candidate: GpuCandidate,
        host: str,
        device: str,
        folder: pathlib.Path,
        arch: str,
        libraries: tuple[str, ...],
    ) -> SimpleNamespace:
        built.append((candidate.name, folder, libraries))
        return SimpleNamespace(library=folder / "libhipcc.so", error="")

    monkeypatch.setattr(gpu_build, "build", build)
    task = Task("atax", SourceMode.ANY, Language.HIP, image="amd")
    spec = cast(BenchSpec, SimpleNamespace(short_name="atax"))

    sut = adapter.device_submission(task, spec, cast(object, None), "hip", tmp_path)  # pyright: ignore[reportArgumentType] -- test double

    ((name, folder, libraries),) = built
    assert (name, libraries) == ("hipcc", ("hipblas",))  # the default candidate, with the form's library
    assert folder.parent == tmp_path and folder.name.startswith("alloy-gpu-")  # inside the episode's folder
    assert sut.library == str(folder / "libhipcc.so") and not sut.source
    without_folder = adapter.device_submission(task, spec, cast(object, None), "hip")  # pyright: ignore[reportArgumentType] -- test double
    assert (without_folder.source, without_folder.library) == ("host", None)


def test_a_gpu_form_without_libraries_is_submitted_as_its_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    form = SimpleNamespace(code="host", device_code="device", libraries=(), workspace_bytes="0")
    monkeypatch.setattr(adapter, "render_canonical", lambda *args: form)
    task = Task("tsvc_2_vpv", SourceMode.ANY, Language.HIP, image="amd")

    sut = adapter.device_submission(
        task,
        cast(BenchSpec, SimpleNamespace(short_name="tsvc_2_vpv")),
        cast(object, None),  # pyright: ignore[reportArgumentType] -- test double
        "hip",  # pyright: ignore[reportArgumentType] -- test double
    )

    assert (sut.source, sut.device_source, sut.library) == ("host", "device", None)


def test_a_crash_of_alloys_timing_fails_the_profile_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A crash delivered as the plain program would read as an episode in which Alloy found nothing faster."""
    task = Task("tsvc_2_vpv", SourceMode.ANY, Language.C)

    def crashed(*_: object, **__: object) -> object:
        raise RuntimeError("the reference crashed")

    monkeypatch.setattr(adapter, "pipeline_sdfg", lambda *args: None)
    monkeypatch.setattr(adapter, "nothing_to_generate", lambda *args: False)
    monkeypatch.setattr(adapter, "scratch_folder", lambda spec: tmp_path)
    monkeypatch.setattr(adapter, "judge_client", lambda: None)
    monkeypatch.setattr(adapter, "grade", lambda *args: None)
    monkeypatch.setattr(adapter, "plain", lambda *args: BASE)
    monkeypatch.setattr(adapter, "generated", crashed)

    with pytest.raises(RuntimeError, match="the reference crashed"):
        adapter.optimize(task, "canon", lambda *args: BASE, lambda schema, data: tmp_path)


PLAIN_GRADE = ScorePreview(correct=True, speedup=1.0, native_ns=1, baseline_ns=1, baseline="c", speedups={})


@pytest.mark.parametrize(
    ("plain_grade", "expected"),
    [(None, Outcome.NOT_GRADED), (PLAIN_GRADE, Outcome.DEADLINE)],
    ids=["judge", "deadline"],
)
def test_a_pick_that_was_never_graded_is_recorded_so(
    plain_grade: ScorePreview | None, expected: Outcome, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Reproducer (never remove): a pick without a grade was recorded as one that graded slower."""
    told: list[Outcome] = []
    scope = SimpleNamespace(scope=SimpleNamespace(symbol="s0"), builds=[Fake("ref")])
    result = SimpleNamespace(program=None, scopes=[scope], winners={"s0": Fake("pick")}, timings=None)

    def records(found: object, matrix: object, delivered: object, outcome: Outcome, timed: object) -> tuple[()]:
        assert delivered is None
        told.append(outcome)
        return ()

    monkeypatch.setattr(adapter, "budget", lambda spec: 0.0)
    monkeypatch.setattr(adapter, "pipeline_sdfg", lambda *args: None)
    monkeypatch.setattr(adapter, "nothing_to_generate", lambda *args: False)
    monkeypatch.setattr(adapter, "scratch_folder", lambda spec: tmp_path)
    monkeypatch.setattr(adapter, "judge_client", lambda: None)
    monkeypatch.setattr(adapter, "grade", lambda *args: plain_grade)
    monkeypatch.setattr(adapter, "plain", lambda *args: BASE)
    monkeypatch.setattr(adapter, "generated", lambda *args, **kwargs: result)
    monkeypatch.setattr(adapter, "Linker", lambda *args: None)
    monkeypatch.setattr(adapter, "scope_records", records)

    sut = adapter.optimize(
        Task("tsvc_2_vpv", SourceMode.ANY, Language.C), "canon", lambda *args: BASE, lambda schema, data: tmp_path
    )

    assert sut is BASE and told == [expected]


def test_defaults_that_fail_the_check_deliver_the_plain_program_with_their_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Reproducer (never remove): ``DefaultsFailed`` ended the episode, so it delivered no program at all."""
    kept: list[object] = []

    def failed(*_: object, **__: object) -> object:
        raise api.DefaultsFailed("the default build of every scope disagrees with DaCe's default build")

    def keep(schema: int, data: object) -> pathlib.Path:
        kept.append(data)
        return tmp_path

    monkeypatch.setattr(adapter, "pipeline_sdfg", lambda *args: None)
    monkeypatch.setattr(adapter, "nothing_to_generate", lambda *args: False)
    monkeypatch.setattr(adapter, "scratch_folder", lambda spec: tmp_path)
    monkeypatch.setattr(adapter, "judge_client", lambda: None)
    monkeypatch.setattr(adapter, "grade", lambda *args: None)
    monkeypatch.setattr(adapter, "plain", lambda *args: BASE)
    monkeypatch.setattr(adapter, "generated", failed)

    sut = adapter.optimize(Task("tsvc_2_vpv", SourceMode.ANY, Language.C), "canon", lambda *args: BASE, keep)

    assert sut is BASE
    (data,) = kept
    assert isinstance(data, dict)
    ((chosen, note),) = [(scope["chosen"], scope["note"]) for scope in data["scopes"]]
    assert (chosen, note) == ("none", "the plain program: Alloy's default builds failed the check")


def test_a_kernels_manifest_is_found_where_its_folder_and_module_names_differ() -> None:
    spec = BenchSpec.load("ls3df_rayleigh_ritz_rotation")

    sut = adapter.manifest_of(spec, Precision.FP64)

    assert sut.path.name == "ls3df_rayleigh_ritz_rotation.yaml"


# Reproducer: alloy_reference told the agent that it answers HIP tasks, which the judge refuses (49e3ca8)
def test_only_the_modes_that_take_gpu_code_offer_it() -> None:
    from hpcagent_agent.tools import registry

    from alloy.hb_plugin.tools.alloy import GPU_NOTE, MODES

    told = {mode: registry.REGISTRY[f"alloy_{mode}"].spec for mode in MODES}

    offering = {mode for mode, spec in told.items() if isinstance(spec, registry.Spec) and GPU_NOTE in spec.description}
    assert offering == {"profile", "speculative"}
