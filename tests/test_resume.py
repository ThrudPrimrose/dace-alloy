# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A stopped search resumes where it stopped: finished compiles, linked programs and screened variants are kept."""

import pathlib
import subprocess

import pytest

from alloy.backend import build
from alloy.backend.candidates import Candidate
from alloy.evaluate import timing
from alloy.evaluate.link import Linker
from alloy.evaluate.verify import Verdict
from alloy.frontend.inputs import Draw, Grading
from helpers import MATRIX, SCALE_MANIFEST, handwritten_archive, program_and_cases

CANDIDATES = ("a", "b", "c", "d", "e")


def variants_in(tmp_path: pathlib.Path) -> timing.Variants:
    """The reference and five candidates, each program folder stamped as :meth:`Linker.compile` leaves it."""
    folders = {}
    for name in (timing.REFERENCE, *CANDIDATES):
        folder = tmp_path / "programs" / name
        folder.mkdir(parents=True)
        (folder / "alloy.stamp").write_text(f"stamp-{name}")
        folders[name] = folder
    return timing.Variants(folders, dict.fromkeys(folders, "exact"), "s", ("out",), frozenset(), Grading())


class MeasureSpy:
    """Records the variants of every screening round; ``fail_at`` makes that round raise, as a killed job stops."""

    def __init__(self, fail_at: int = -1) -> None:
        self.rounds: list[list[str]] = []
        self.fail_at = fail_at

    def __call__(self, variants: timing.Variants, *_: object) -> dict[str, timing.Measured]:
        if len(self.rounds) == self.fail_at:
            raise KeyboardInterrupt
        self.rounds.append(list(variants.folders))
        return {n: timing.Measured(1.0, 0.9, 1.1, Verdict("exact")) for n in variants.folders}


def screen(variants: timing.Variants, path: pathlib.Path) -> timing.Checkpoint | None:
    draw = Draw(values={}, sizes={"N": 64})
    return timing.screened(variants, draw, 1, (0,), 3, 2, path, None)


def test_a_screen_stopped_midway_resumes_with_the_arms_it_had_not_timed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variants, path = variants_in(tmp_path), tmp_path / "timing" / "s.json"
    monkeypatch.setattr(timing, "measure", MeasureSpy(fail_at=1))
    with pytest.raises(KeyboardInterrupt):
        screen(variants, path)
    spy = MeasureSpy()
    monkeypatch.setattr(timing, "measure", spy)

    sut = screen(variants, path)

    assert spy.rounds == [[timing.REFERENCE, "c", "d"], [timing.REFERENCE, "e"]]
    assert sut is not None and set(sut.screen) == {timing.REFERENCE, *CANDIDATES}


def test_an_arm_whose_program_changed_since_the_checkpoint_is_timed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variants, path = variants_in(tmp_path), tmp_path / "timing" / "s.json"
    monkeypatch.setattr(timing, "measure", MeasureSpy())
    screen(variants, path)
    (variants.folders["b"] / "alloy.stamp").write_text("rebuilt")
    spy = MeasureSpy()
    monkeypatch.setattr(timing, "measure", spy)

    screen(variants, path)

    assert spy.rounds == [[timing.REFERENCE, "b"]]


def test_a_screen_past_its_deadline_times_nothing_and_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = MeasureSpy()
    monkeypatch.setattr(timing, "measure", spy)

    sut = timing.screened(
        variants_in(tmp_path), Draw(values={}, sizes={"N": 64}), 1, (0,), 3, 2, tmp_path / "t.json", 0.0
    )

    assert (sut, spy.rounds) == (None, [])


class RunSpy:
    """Counts the compiler runs ``subprocess.run`` makes, passing every call through."""

    def __init__(self) -> None:
        self.compiles = 0
        self.real = subprocess.run

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.compiles += "-c" in command
        return self.real(command, **kwargs)  # type: ignore[call-overload, no-any-return]


def test_a_resumed_sweep_reuses_a_compile_of_the_same_source_and_redoes_a_changed_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, obj = tmp_path / "v0.c", tmp_path / "builds" / "c-gcc.o"
    obj.parent.mkdir()
    source.write_text("double f(double x) { return 2.0 * x; }\n")
    candidate = Candidate("c", "gcc")
    flags = candidate.flags(MATRIX)
    first = build.compile_candidate(source, obj, candidate, MATRIX, flags)
    spy = RunSpy()
    monkeypatch.setattr(subprocess, "run", spy)  # build calls subprocess.run through the module

    again = build.compile_candidate(source, obj, candidate, MATRIX, flags)
    source.write_text("double f(double x) { return 3.0 * x; }\n")
    changed = build.compile_candidate(source, obj, candidate, MATRIX, flags)

    assert (first.returncode, again.returncode, changed.returncode) == (0, 0, 0)
    assert spy.compiles == 1


def test_a_resumed_link_reuses_the_program_of_the_same_archives_and_relinks_a_changed_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program, _ = program_and_cases(tmp_path, "scale", SCALE_MANIFEST)
    (scope,) = program.scopes
    linker = Linker(program, MATRIX, tmp_path / "out")
    double, triple = (tmp_path / "double", tmp_path / "triple")
    for folder in (double, triple):
        folder.mkdir()
    double_archive = handwritten_archive(double, scope, "for (int64_t i = 0; i < N; ++i) out[i] = 2.0 * a[i];")
    triple_archive = handwritten_archive(triple, scope, "for (int64_t i = 0; i < N; ++i) out[i] = 3.0 * a[i];")
    linker.compile({scope.symbol: double_archive}, "pick")
    links: list[str] = []
    sdfg_type = type(program.sdfg)
    real = sdfg_type.compile

    def counted(sdfg: object, **kwargs: object) -> object:
        links.append("link")
        return real(sdfg, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(sdfg_type, "compile", counted)

    linker.compile({scope.symbol: double_archive}, "pick")
    linker.compile({scope.symbol: triple_archive}, "pick")

    assert links == ["link"]
