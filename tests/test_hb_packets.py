# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Alloy for an LLM agent: the ``alloy_<mode>`` tools' judge route answers with a library in the bench C ABI, built
from plain C/C++ translation units (no DaCe runtime) by a Makefile the agent can rerun, which the judge grades
correct. The ``alloy`` CI job runs it."""

import contextlib
import hashlib
import json
import pathlib
import subprocess
import sys
import threading
import urllib.request
from collections.abc import Generator, Iterator
from http import HTTPMethod, HTTPStatus

import pytest
from hpcagent_bench import config, packets, plugins, prompt_build
from hpcagent_bench.api import RunConfig
from hpcagent_bench.categories import Baseline, InputMode, Language, Oracle
from hpcagent_bench.config_codes import SubmitFeedback
from hpcagent_bench.harness import plugin_records, tools
from hpcagent_bench.harness.envelope import Submission
from hpcagent_bench.harness.judge_scheduler import DeviceSlot
from hpcagent_bench.harness.judge_wire import GradeAnswer, JudgeAnswer
from hpcagent_bench.harness.routes import ROUTES, RouteRequest
from hpcagent_bench.harness.sandbox import AGENT_FOLDERS_LOG, AgentFolderLine
from hpcagent_bench.plugin_api import ServiceConfig, make_server

from alloy.hb_plugin.workbench import CodegenAnswer
from alloy.jsontype import Json
from alloy.mode import Mode
from helpers import SMALL_GRADES, bench_config

KERNEL = "tsvc_2_vpv"


class FakeJudge:
    """The part of the judge's request handler a route uses; keeps the last answer."""

    def __init__(self) -> None:
        self.cfg = RunConfig()
        self.code = 0
        self.answer: dict[str, object] = {}

    def reply(self, code: int, payload: JudgeAnswer) -> None:
        self.code, self.answer = code, payload.to_json()

    @contextlib.contextmanager
    def device_slot(self) -> Generator[DeviceSlot]:
        yield DeviceSlot("cpu", 0)


def call(mode: str, shared: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> FakeJudge:
    """``POST /alloy/<mode>`` for :data:`KERNEL` on episode ``e1``, writing into the shared folder ``shared``."""
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(shared))
    plugins.load()
    judge = FakeJudge()
    ROUTES["alloy"].handler(judge, RouteRequest(HTTPMethod.POST, ["alloy", mode], {}, {"kernel": KERNEL}, "e1"))  # pyright: ignore[reportArgumentType] -- test double
    return judge


@pytest.fixture
def judge_url(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[str]:
    """An in-process judge grading at S, as HPCAgent-Bench's own suite does."""
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))
    server = make_server(
        "127.0.0.1", 0, ServiceConfig(baseline=Baseline.C, oracle=Oracle.AUTO, input_mode=InputMode.ANY, repeat=3)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with bench_config(SMALL_GRADES):
        yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def made(result: dict[str, object]) -> pathlib.Path:
    """What an agent does with the answer: ``make`` in the folder, then the library it wrote."""
    folder = pathlib.Path(str(result["folder"]))
    subprocess.run(["make", "-C", str(folder)], check=True, capture_output=True)
    return folder / str(result["builds"])


def graded(url: str, result: dict[str, object]) -> GradeAnswer:
    submission = Submission(
        language=Language.C, library=str(made(result)), workspace_bytes=str(result["workspace_bytes"])
    )
    with config.overridden("service.submit_feedback", SubmitFeedback.FULL):  # the measured grade, not the verdict
        grade = tools.JudgeClient(url).submit(submission, KERNEL)
    assert isinstance(grade, GradeAnswer), grade
    return grade


def test_the_speculative_tool_answers_c_sources_and_a_makefile_the_agent_submits_from_its_episode_folder(
    judge_url: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An LLM run gives each episode a folder through the run's folder log (the judge refuses a path outside it); the
    answer is C sources and a Makefile, and the library the agent makes from them grades correct."""
    run, agent = tmp_path / "run", tmp_path / "agent-0"
    run.mkdir()
    agent.mkdir()
    line = AgentFolderLine(episode_id="e1", folder=agent.name)
    (run / AGENT_FOLDERS_LOG).write_text(line.model_dump_json() + "\n")
    monkeypatch.setenv("RUN_DIR", str(run))
    monkeypatch.setenv("HPCAGENT_BENCH_EPISODE_ID", "e1")

    sut = call("speculative", tmp_path, monkeypatch)

    assert sut.code == HTTPStatus.OK, sut.answer
    result = sut.answer["result"]
    assert isinstance(result, dict)
    folder = pathlib.Path(str(result["folder"]))
    assert folder.is_relative_to(agent)
    assert not (folder / str(result["builds"])).exists(), "the agent builds the library, not the tool"
    entry = (folder / "program.c").read_text()
    assert "#include <dace" not in entry and '#include "dace' not in entry, "the entry needs no DaCe runtime"
    for scope in result["scopes"]:
        assert (folder / scope["source"]).is_file()
        assert scope["compiler"] in (folder / "Makefile").read_text()
    assert "## " in pathlib.Path(str(result["report"])).read_text(), "the answer names the report's file"
    (call_kept,) = recorded_calls(agent)  # the episode's record names the call and what it returned
    assert (call_kept["tool"], call_kept["ok"], call_kept["arguments"]) == (
        "alloy_speculative",
        True,
        {"kernel": KERNEL},
    )
    assert call_kept["library_sha256"] == result["checked_sha256"] != ""
    units = call_kept["unit_sha256"]
    assert isinstance(units, dict) and isinstance(scopes := result["scopes"], list)
    assert set(units) == {"program.c", *(scope["source"] for scope in scopes)}
    grade = graded(judge_url, result)
    assert grade.build_ok is True and grade.correct is True, grade.detail


def recorded_calls(folder: pathlib.Path) -> list[dict[str, object]]:
    data = plugin_records.found(folder)["alloy"].data
    assert isinstance(data, dict) and isinstance(data["tools"], list)
    return [c for c in data["tools"] if isinstance(c, dict)]  # pyright: ignore[reportReturnType] -- test double


def test_a_gpu_answer_records_the_hash_of_each_source_it_wrote(tmp_path: pathlib.Path) -> None:
    """Reproducer (never remove): a GPU answer recorded an empty hash of a ``program.c`` it never wrote."""
    plugins.load()
    answered_units = sys.modules[ROUTES["alloy"].handler.__module__].answered_units
    answer = CodegenAnswer(mode=Mode.SPECULATIVE, folder=str(tmp_path), make="", builds="", workspace_bytes="0",
                           scopes=(), report="")  # fmt: skip
    sources = {"program.hip": b"host", "device.hip": b"device"}
    for name, source in sources.items():
        (tmp_path / name).write_bytes(source)

    assert answered_units(answer, "hip") == {n: hashlib.sha256(s).hexdigest() for n, s in sources.items()}
    with pytest.raises(FileNotFoundError):
        answered_units(answer, "c")


@pytest.mark.parametrize("packet", ["alloy-profile", "alloy-speculative", "alloy"])
def test_an_alloy_packet_lets_the_agent_submit_the_library_its_tool_built(packet: str) -> None:
    plugins.load()

    assert dict(packets.resolve(packet, "c").env)["JUDGE_INPUT_MODE"] == InputMode.ANY.text


def test_the_full_packet_offers_every_alloy_tool_and_does_not_tell_the_agent_to_call_one_first() -> None:
    plugins.load()

    sut = packets.resolve("alloy", "c")
    halves = [half for layer in prompt_build.overlays_for([], packet="alloy") for half in (layer.agent, layer.task)]

    assert set(sut.tools) == {"alloy_profile", "alloy_speculative", "alloy_isa"}
    assert set(sut.skills) == {"alloy", "alloy-isa"}
    assert [[(item.after, item.block.id) for item in half.insert] for half in halves] == [[("intro", "alloy")]] * 2
    assert not any(half.set or half.remove for half in halves)
    text = halves[0].insert[0].block.text
    assert text.startswith("## Alloy")
    assert "Call it first" not in text
    assert "Call Alloy and `submit`" not in text


def test_the_isa_packet_offers_the_lookup_with_build_check_and_leaves_the_input_mode_to_the_benchmark() -> None:
    plugins.load()

    sut = packets.resolve("alloy-isa", "c")

    assert sut.tools == ("alloy_isa", "build_check")
    assert sut.skills == ("alloy-isa",)
    assert "JUDGE_INPUT_MODE" not in dict(sut.env)


@pytest.mark.parametrize(
    ("packet", "language", "target"),
    [
        ("alloy-isa-sm90", "cuda", "sm90"),
        ("alloy-isa-gfx942", "hip", "gfx942"),
        ("alloy-isa-tensix", "c", "tensix"),
        ("alloy-isa-softhier", "c", "softhier"),
    ],
)
def test_target_scoped_e3_isa_packets_pin_alloy_isa_targets(packet: str, language: str, target: str) -> None:
    plugins.load()
    sut = packets.resolve(packet, language)
    assert sut.tools == ("alloy_isa", "build_check")
    assert dict(sut.env).get("ALLOY_ISA_TARGETS") == target


def test_alloy_declares_the_openmp_runtime_its_candidates_link() -> None:
    alloy = next(plugin for plugin in plugins.register() if plugin.name == "alloy")

    assert alloy.manifest.openmp == "libomp"


def test_a_mode_alloy_does_not_have_is_not_found(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = call("fastest", tmp_path, monkeypatch)

    assert sut.code == HTTPStatus.NOT_FOUND
    assert "profile" in str(sut.answer["error"]) and "speculative" in str(sut.answer["error"])


def isa_call(command: str, arguments: list[str]) -> FakeJudge:
    plugins.load()
    judge = FakeJudge()
    body = {"command": command, "arguments": arguments}
    ROUTES["alloy"].handler(judge, RouteRequest(HTTPMethod.POST, ["alloy", "isa"], {}, body, "e1"))  # pyright: ignore[reportArgumentType] -- test double
    return judge


def test_the_isa_tool_answers_a_lookup() -> None:
    sut = isa_call("lookup", ["avx2", "add", "f64"])

    assert sut.code == HTTPStatus.OK
    assert "_mm256_add_pd" in str(sut.answer)


def test_an_infeasible_ask_reaches_the_agent_as_an_answer_with_its_block_and_nearest_requests() -> None:
    sut = isa_call("ask", ["avx512", "add", "--x", "vector:f32:100", "--no-verify"])

    assert sut.code == HTTPStatus.OK, sut.answer
    assert "infeasible (shape)" in str(sut.answer) and "block: 16" in str(sut.answer)
    assert "nearest: x vector:f32:96" in str(sut.answer)


def test_an_invalid_ask_reaches_the_agent_with_its_reason() -> None:
    sut = isa_call("ask", ["avx512", "frobnicate", "--x", "vector:f32:16", "--no-verify"])

    assert sut.code == HTTPStatus.BAD_REQUEST
    assert "no operation 'frobnicate'" in str(sut.answer)


def test_the_isa_tool_refuses_a_query_it_does_not_serve() -> None:
    assert isa_call("validate", []).code == HTTPStatus.BAD_REQUEST


def test_each_isa_query_of_an_episode_appends_one_tool_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))

    with bench_config({"grading.require_agent_folders": False}):  # the episode writes the shared root itself
        isa_call("lookup", ["avx2", "fma", "f64"])
        isa_call("validate", [])

    sut = recorded_calls(tmp_path)
    assert [(c["tool"], c["ok"], c["library_sha256"], c["unit_sha256"]) for c in sut] == [
        ("alloy_isa", True, "", {}),
        ("alloy_isa", False, "", {}),
    ]
    assert sut[0]["arguments"] == {"command": "lookup", "arguments": "['avx2', 'fma', 'f64']"}


def test_the_isa_tool_reports_a_bad_name_as_the_agents_mistake() -> None:
    sut = isa_call("lookup", ["avx2", "fmadd", "f64"])

    assert sut.code == HTTPStatus.BAD_REQUEST
    assert "did you mean fma" in str(sut.answer)


def test_the_alloy_tools_send_the_task_language_that_selects_the_gpu_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from hpcagent_agent.tools import http_json

    from alloy.hb_plugin.tools import alloy as alloy_tools

    sent: list[Json] = []
    monkeypatch.setenv("LANGUAGE", "hip")

    def recorded(url: str, data: bytes, timeout: float) -> Json:
        sent.append(json.loads(data))
        return {"result": {}}

    monkeypatch.setattr(http_json, "call_json", recorded)

    alloy_tools.poster("speculative")({"kernel": KERNEL})

    assert sent[0]["language"] == "hip"


def test_the_stub_agent_proves_itself_to_a_judge_that_answers_its_harness_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Reproducer (never remove): bench 1.2.1's judge refused the stub, which sent the agent's request without a token."""
    from hpcagent_bench.categories import Language, SourceMode
    from hpcagent_bench.harness.task import Task
    from hpcagent_bench.harness.tools import JudgeClient
    from hpcagent_bench.plugin_api import upstream_headers

    from alloy.hb_plugin.tuners import AlloyToolStub

    sent: list[urllib.request.Request] = []

    def answered(self: JudgeClient, req: urllib.request.Request) -> bytes:
        sent.append(req)
        (tmp_path / "Makefile").write_text("all:\n")
        return json.dumps({"result": {"folder": str(tmp_path), "builds": "lib.so", "workspace_bytes": 0}}).encode()

    monkeypatch.setattr(JudgeClient, "exchange", answered)

    sut = AlloyToolStub("dace_cpu_canon_alloy_stub", workdir=tmp_path).tune(
        Task(KERNEL, SourceMode.ANY, Language.C), "canon_cpu"
    )

    (request,) = sent
    assert isinstance(request.data, bytes)
    assert json.loads(request.data)["language"] == "c"  # bench 1.2.1 refuses to guess it without $LANGUAGE
    assert request.full_url.endswith("/alloy/speculative")
    assert {k.lower(): v for k, v in upstream_headers().items()}.items() <= {
        k.lower(): v for k, v in request.header_items()
    }.items()
    assert sut.library == str(tmp_path / "lib.so")
