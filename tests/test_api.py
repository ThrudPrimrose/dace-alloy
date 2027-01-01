# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
import dataclasses
import math
import pathlib
import re

import dace
import numpy as np
import pytest

from alloy import api
from alloy.backend.build import Build, Remarks
from alloy.backend.candidates import Candidate, one_factor_at_a_time
from alloy.backend.sweep import ScopeReport
from alloy.evaluate import timing
from alloy.evaluate.link import Linker
from alloy.evaluate.timing import Measured, ProgramTiming, ScopeTiming, Timings
from alloy.evaluate.verify import Status, Verdict, Verification
from alloy.frontend import scopes
from alloy.frontend.inputs import Manifest
from alloy.heuristics import predict
from alloy.mode import Mode
from helpers import MATRIX, REDUCTIONS, SCALE_MANIFEST, gcc_and_clang, gcc_only, load_program, write_manifest

N = dace.symbol("N")


@dace.program
def roots(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = np.sqrt(x[i])
    for i in dace.map[0:N]:
        z[i] = y[i] * 2.0


def test_profile_mode_needs_a_manifest_to_know_the_sizes_it_times_at(tmp_path: pathlib.Path) -> None:
    sdfg = load_program(f"{REDUCTIONS}:scale").to_sdfg()

    with pytest.raises(ValueError, match="profile mode times at declared sizes, so it needs a manifest"):
        api.generate(sdfg, tmp_path / "out", matrix=gcc_only(tmp_path))


def test_without_a_manifest_a_program_any_input_suits_is_verified_on_derived_draws_and_its_picks_linked(
    tmp_path: pathlib.Path,
) -> None:
    sdfg = load_program(f"{REDUCTIONS}:scale").to_sdfg()

    sut = api.generate(sdfg, tmp_path / "out", matrix=gcc_only(tmp_path), mode=Mode.SPECULATIVE)

    assert sut.verification is not None and sut.timings is None and sut.predictions is not None
    (rep,) = sut.scopes
    assert (
        sut.winners is not None and sut.verification.verdicts[rep.scope.symbol][sut.winners[rep.scope.symbol].name].ok
    )
    assert (tmp_path / "out" / "best" / "Makefile").is_file()


def test_without_a_manifest_a_program_whose_inputs_have_a_domain_is_refused_before_the_sweep(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(api.Unverifiable, match="calls sqrt, so its inputs need a manifest"):
        api.generate(roots.to_sdfg(), tmp_path / "out", matrix=gcc_only(tmp_path), mode=Mode.SPECULATIVE)

    assert not (tmp_path / "out").exists()


def test_reference_mode_links_every_scopes_default_build_without_inputs(tmp_path: pathlib.Path) -> None:
    sut = api.generate(roots.to_sdfg(), tmp_path / "out", matrix=gcc_only(tmp_path), mode=Mode.REFERENCE)

    assert len(sut.scopes) == 2 and sut.verification is None
    assert sut.winners == {rep.scope.symbol: rep.builds[0] for rep in sut.scopes}
    assert sut.report.is_file()


def test_a_program_without_a_loop_nest_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    sdfg = dace.SDFG("no_nest")
    sdfg.add_array("x", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write("x"), None, dace.Memlet("x[0]"))

    with pytest.raises(ValueError, match="no_nest: no top-level loop nest"):
        api.generate(sdfg, tmp_path / "out", matrix=gcc_only(tmp_path))


def test_a_small_program_goes_through_the_whole_sweep_and_links_a_verified_winner(tmp_path: pathlib.Path) -> None:
    """``scale``: one scope, every single-factor variant of gcc and clang, each built, verified on fuzzed inputs and
    timed, and the winner linked into alloy_full."""
    matrix = gcc_and_clang(tmp_path)
    matrix = dataclasses.replace(
        matrix, timing=dataclasses.replace(matrix.timing, screen_reps=3, final_reps=5, max_program_cache_factor=1.0)
    )
    manifest = write_manifest(tmp_path, "scale", SCALE_MANIFEST)
    sdfg = load_program(f"{REDUCTIONS}:scale").to_sdfg()
    (scope,) = scopes.outline(sdfg, matrix.libm_calls).scopes
    swept = one_factor_at_a_time(matrix, scope)

    sut = api.generate(sdfg, tmp_path / "out", manifest=manifest, matrix=matrix)

    (report,) = sut.scopes
    assert {candidate.compiler for candidate in swept} == {"gcc", "clang"}
    assert {"", "contract", "noerrno"} <= {candidate.fp_level for candidate in swept}
    assert len(report.builds) + len(report.pruned) == len(swept)
    assert not [build.name for build in report.builds if build.error]
    assert sut.verification is not None and sut.timings is not None
    verdicts = sut.verification.verdicts[scope.symbol]
    assert all(verdicts[build.name].ok for build in report.builds if not build.duplicate_of)
    assert {"c_gcc_strict_default_none_serial", "c_clang_strict_default_none_serial"} <= set(
        sut.timings.scopes[scope.symbol].screen
    ), "the serial builds are screened like any other candidate"
    full = sut.timings.program.variants["alloy_full"]
    assert full.verdict.ok and math.isfinite(full.median)


def last_distinct_build(rep: ScopeReport) -> str:
    """A candidate the sweep has no other reason to pick: never the reference every default falls back to."""
    name = next(b.name for b in reversed(rep.builds) if not b.duplicate_of and not b.error and b.archive)
    assert name != rep.builds[0].name, "the matrix must give the scope a second distinct build"
    return name


def picked(reports: list[ScopeReport], full: Verdict) -> Timings:
    """Timings naming each scope's last distinct build, with ``full`` as alloy-full's verdict."""
    measured = Measured(1e-3, 1e-3, 1e-3, full)
    named = {r.scope.symbol: last_distinct_build(r) for r in reports}
    scoped = {
        symbol: ScopeTiming(
            {timing.REFERENCE: measured, name: measured}, {timing.REFERENCE: measured}, name, {"N": 64}, {"N": 64}
        )
        for symbol, name in named.items()
    }
    return Timings(scoped, ProgramTiming({"alloy_full": measured, "dace_default": measured}, {"N": 64}))


def assert_best_is(sut: api.Result, names: dict[str, str]) -> None:
    assert sut.winners is not None and sut.best is not None
    assert {symbol: build.name for symbol, build in sut.winners.items()} == names
    assert {scope.symbol: scope.candidate for scope in sut.best.scopes} == names
    folder = sut.report.parent / "best"
    for scope in sut.best.scopes:
        winner = sut.winners[scope.symbol]
        assert (folder / scope.source).read_bytes() == winner.source.read_bytes()
        assert scope.flags == winner.flags


def test_what_best_links_is_the_build_the_speculative_pick_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdfg = load_program(f"{REDUCTIONS}:scale").to_sdfg()
    names: dict[str, str] = {}

    def choose(rep: ScopeReport, *_: object, **__: object) -> Build:
        names[rep.scope.symbol] = last_distinct_build(rep)
        return next(b for b in rep.builds if b.name == names[rep.scope.symbol])

    monkeypatch.setattr(predict, "choose", choose)
    monkeypatch.setattr(predict, "predictions", lambda *_: {})  # measures the machine, and the pick is stubbed

    sut = api.generate(sdfg, tmp_path / "out", matrix=gcc_only(tmp_path), mode=Mode.SPECULATIVE)

    assert_best_is(sut, names)


def profile_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: Verdict
) -> tuple[api.Result, list[ScopeReport]]:
    """A profile run of ``scale`` whose timing names a winner without timing anything."""
    manifest = write_manifest(tmp_path, "scale", SCALE_MANIFEST)
    seen: list[ScopeReport] = []

    def time_program(_: object, reports: list[ScopeReport], *__: object) -> Timings:
        seen.extend(reports)
        return picked(reports, full)

    monkeypatch.setattr(timing, "time_program", time_program)
    sdfg = load_program(f"{REDUCTIONS}:scale").to_sdfg()
    return api.generate(sdfg, tmp_path / "out", manifest=manifest, matrix=gcc_only(tmp_path)), seen


def test_what_best_links_is_the_build_the_timing_names(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut, (rep,) = profile_run(tmp_path, monkeypatch, Verdict("pass"))

    assert_best_is(sut, {rep.scope.symbol: last_distinct_build(rep)})


@pytest.mark.parametrize("winner", [0, 1], ids=["the defaults won", "another build won"])
def test_defaults_that_disagree_with_dace_are_never_linked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, winner: int
) -> None:
    """Reproducer (never remove): when the winners failed together, the unchecked defaults were linked, even when they
    were the program that had just failed."""
    linker, rep, verification, manifest = two_builds(tmp_path)
    monkeypatch.setattr(timing, "defaults_verdict", lambda *_: Verdict("fail", detail="out: outside the band"))
    timings = timings_won_by(rep, winner, Verdict("fail", detail="out: outside the band"))

    with pytest.raises(api.DefaultsFailed, match="outside the band"):
        api.timed_winners(linker, [rep], timings, verification, manifest)


@pytest.mark.parametrize(("full", "defaults"), [("fail", "pass"), ("ungradeable", "ungradeable")])
def test_defaults_that_replace_the_timed_winners_come_with_the_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: Status, defaults: Status
) -> None:
    """Reproducer (never remove): profile mode replaced its winners by the defaults and the report gave no reason."""
    linker, rep, verification, manifest = two_builds(tmp_path)
    monkeypatch.setattr(timing, "defaults_verdict", lambda *_: Verdict(defaults))

    sut = api.timed_winners(linker, [rep], timings_won_by(rep, 1, Verdict(full, detail="why")), verification, manifest)

    assert sut == ({rep.scope.symbol: rep.builds[0]}, f"{full} why")


def two_builds(tmp_path: pathlib.Path) -> tuple[Linker, ScopeReport, Verification, Manifest]:
    """``scale``'s scope with a default build and another one, neither compiled."""
    manifest = write_manifest(tmp_path, "scale", SCALE_MANIFEST)
    program = scopes.outline(load_program(f"{REDUCTIONS}:scale").to_sdfg(), MATRIX.libm_calls)
    candidates = (Candidate("c", "gcc"), Candidate("c", "gcc", fp_level="contract"))
    builds = tuple(
        Build(c, c.name(MATRIX), tmp_path / "v0.c", tmp_path / "lib.a", (), c.name(MATRIX), Remarks(1, ()))
        for c in candidates
    )
    verification = Verification({}, frozenset(), {}, tmp_path)
    return Linker(program, MATRIX, tmp_path / "out"), ScopeReport(program.scopes[0], builds), verification, manifest


def timings_won_by(rep: ScopeReport, winner: int, full: Verdict) -> Timings:
    """Timings whose winner is ``rep``'s build number ``winner``, with ``full`` as alloy-full's verdict."""
    measured = Measured(1e-3, 1e-3, 1e-3, full)
    name = rep.builds[winner].name if winner else timing.REFERENCE
    scope_timing = ScopeTiming({}, {}, name, {"N": 64}, {"N": 64})
    return Timings({rep.scope.symbol: scope_timing}, ProgramTiming({"alloy_full": measured}, {"N": 64}))


def test_verified_mode_times_nothing(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): verified mode with a manifest ran the full timing."""
    linker, rep, verification, manifest = two_builds(tmp_path)
    timed: list[object] = []
    monkeypatch.setattr(timing, "time_program", lambda *args: timed.append(args))

    sut = api.selected(
        Mode.VERIFIED, linker.program, [rep], verification, linker, MATRIX, manifest, None,
        finite_inputs=False, time_locally=True,
    )  # fmt: skip

    assert (sut, timed) == (({}, None, None, ""), [])


@pytest.mark.parametrize("with_manifest", [False, True])
def test_running_sizes_that_miss_a_size_are_refused_before_the_sweep(
    tmp_path: pathlib.Path, with_manifest: bool
) -> None:
    """Reproducer (never remove): a misspelled running size was ignored, and the builds were ranked at another size."""
    manifest = write_manifest(tmp_path, "scale", SCALE_MANIFEST) if with_manifest else None
    sdfg, out = load_program(f"{REDUCTIONS}:scale").to_sdfg(), tmp_path / "out"

    with pytest.raises(ValueError, match=re.escape("missing ['N'], unknown ['n']")):
        api.generate(sdfg, out, manifest=manifest, mode=Mode.SPECULATIVE, running={"n": 16})

    assert not out.exists()


def test_a_declared_size_the_program_does_not_use_is_no_unknown_size(tmp_path: pathlib.Path) -> None:
    text = SCALE_MANIFEST.replace("    N: 512\n", "    N: 512\n    T: 3\n").replace("[64, 512]", "[64, 512]\n    T: 3")
    manifest = write_manifest(tmp_path, "scale", text)
    program = scopes.outline(load_program(f"{REDUCTIONS}:scale").to_sdfg(), MATRIX.libm_calls)

    api.check_running(program, manifest, {"N": 16, "T": 3})
    with pytest.raises(ValueError, match=re.escape("missing [], unknown ['T']")):
        api.check_running(program, None, {"N": 16, "T": 3})


def test_an_edited_scope_with_two_units_is_refused(tmp_path: pathlib.Path) -> None:
    """Reproducer (never remove): the .cpp unit of a scope silently won over the .c unit the agent had edited."""
    (tmp_path / "scopes").mkdir()
    for name in ("s0.c", "s0.cpp", "s1.c"):
        (tmp_path / "scopes" / name).write_text("")

    with pytest.raises(ValueError, match="s0 has a .c and a .cpp unit"):
        api.edited_units(tmp_path)


def test_winners_the_whole_program_refuses_give_way_to_the_reference(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two scopes each inside the band can compound past it: their combination is what the verdict is about."""
    sut, (rep,) = profile_run(tmp_path, monkeypatch, Verdict("fail"))

    assert_best_is(sut, {rep.scope.symbol: rep.builds[0].name})
