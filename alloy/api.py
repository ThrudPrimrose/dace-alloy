# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Alloy's one entry point: an SDFG in, every scope's candidates built, verified, timed and reported."""

import importlib.util
import numbers
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass

from alloy.flavour import extended_only

extended_only("alloy.api")

import dace

from alloy import configuration_matrix, guidance, machine, report
from alloy.backend import sweep
from alloy.backend.build import Build
from alloy.backend.sweep import ScopeReport
from alloy.configuration_matrix import Matrix
from alloy.evaluate import timing, verify
from alloy.evaluate.link import Best, Linker
from alloy.evaluate.timing import Timings, winning_build
from alloy.evaluate.verify import Verification
from alloy.frontend import inputs, scopes
from alloy.frontend.inputs import Manifest
from alloy.frontend.scopes import Program
from alloy.heuristics import predict, ranges
from alloy.heuristics.predict import Predictions
from alloy.mode import Mode

#: Fuzz draws candidates are verified on.
ITERATIONS = 2


class NothingToGenerate(ValueError):
    """The program has no scope Alloy can take."""


class Unverifiable(ValueError):
    """Speculative mode has no inputs to verify candidates on, so it cannot tell a right build from a wrong one."""


class NotAScope(ValueError):
    """An edited unit names no scope of the program."""


@dataclass(slots=True, frozen=True)
class Result:
    """The outlined program, every scope's builds, their verdicts and timings, the ``best/`` link plan (these three
    ``None`` without a manifest), the speculative predictions (``None`` in profile mode), and the report."""

    program: Program
    scopes: list[ScopeReport]
    verification: Verification | None
    timings: Timings | None
    best: Best | None
    report: pathlib.Path
    predictions: Predictions | None = None
    #: The build linked for each scope (empty when nothing was linked).
    winners: dict[str, Build] | None = None
    #: Do-it-yourself text for the scopes Alloy left short (:func:`guidance.guidance`).
    advice: dict[str, str] | None = None


def test_cases(program: Program, manifest: Manifest | None) -> verify.Cases:
    """Build verification test cases from ``manifest`` or derive domain-safe draws from ``program``.

    :param program: Outlined program to verify.
    :param manifest: Optional benchmark manifest supplying input distributions and tolerances.
    :return: Verification cases.
    :raises Unverifiable: If no manifest is given and inputs cannot be safely derived.
    """
    if manifest is not None:
        draws = [inputs.draw(manifest, i) for i in range(ITERATIONS)]
        return verify.Cases(draws, manifest.outputs, inputs.grading(manifest))
    original = program.original
    if gap := inputs.domain_gap(original):
        raise Unverifiable(f"{original.name}: {gap}, so its inputs need a manifest (or take mode=Mode.REFERENCE)")
    if importlib.util.find_spec("hpcagent_bench") is None:
        raise Unverifiable(f"{original.name}: drawing its inputs needs HPCAgent-Bench: install `dace-alloy[bench]`")
    return verify.Cases([inputs.derived_draw(original, i) for i in range(ITERATIONS)], inputs.derived_outputs(original))


def known_sizes(program: Program, running: dict[str, int] | None) -> dict[str, int] | None:
    """Resolve concrete runtime sizes from SDFG constants and caller-supplied overrides.

    :param program: Outlined program.
    :param running: Optional mapping of free symbol names to runtime extents.
    :return: Complete symbol-to-size mapping, or ``None`` if any free symbol remains unbound.
    """
    constants = {
        k: int(v)
        for k, v in program.original.constants.items()
        if not isinstance(v, bool) and isinstance(v, numbers.Integral)
    }
    sizes = {**constants, **(running or {})}
    return sizes if program.original.free_symbols <= sizes.keys() else None


def roofline_sizes(program: Program, manifest: Manifest | None, matrix: Matrix) -> dict[str, int] | None:
    """Determine problem sizes used by speculative roofline modeling when runtime sizes are unknown.

    :param program: Outlined program.
    :param manifest: Optional manifest whose largest preset is selected.
    :param matrix: Configuration matrix defining target cache-overflow scaling.
    :return: Symbol-to-size mapping, or ``None`` if no preset is available.
    """
    if manifest is not None:
        presets = inputs.presets(manifest)  # the largest: at the smallest every array sits in cache
        return max(presets, key=lambda sizes: timing.footprint(program.original, sizes), default=None)
    base = dict.fromkeys(program.original.free_symbols, inputs.DERIVED_SIZES[0])
    if not base:
        return {}
    target = matrix.timing.final_cache_factor * machine.largest_cache_bytes()
    return timing.sized(program.original, program.original, {str(k): v for k, v in base.items()}, target, target)


def predicted_winners(
    reports: list[ScopeReport],
    verification: Verification,
    predicted: Predictions,
    matrix: Matrix,
    *,
    finite_inputs: bool,
) -> dict[str, Build]:
    """Select each scope's predicted winner.

    :param reports: Per-scope build reports.
    :param verification: Candidate verification results.
    :param predicted: Roofline predictions across scope builds.
    :param matrix: Configuration matrix.
    :param finite_inputs: Whether inputs are guaranteed finite (no NaN or Inf).
    :return: Mapping from scope symbol to chosen :class:`~alloy.backend.build.Build`.
    """
    verdicts = verification.verdicts
    return {
        rep.scope.symbol: predict.choose(
            rep, verdicts.get(rep.scope.symbol, {}), predicted, matrix, finite_inputs=finite_inputs
        )
        for rep in reports
    }


def timed_winners(reports: list[ScopeReport], timings: Timings) -> dict[str, Build]:
    """Select each scope's fastest timed build, reverting all scopes to defaults if combined execution fails verification.

    :param reports: Per-scope build reports.
    :param timings: Whole-program and per-scope timing results.
    :return: Mapping from scope symbol to chosen :class:`~alloy.backend.build.Build`.
    """
    if not timings.program.variants["alloy_full"].verdict.ok:
        return {rep.scope.symbol: rep.builds[0] for rep in reports}
    return {rep.scope.symbol: winning_build(rep, timings.winner(rep.scope.symbol)) for rep in reports}


def verified_together(
    reports: list[ScopeReport],
    winners: dict[str, Build],
    linker: Linker,
    verification: Verification,
    cases: verify.Cases,
) -> dict[str, Build]:
    """``winners``, or every scope's default if the program that runs them all fails verification.

    One winner beside defaults is the program its own verification ran, so only a mix of two or more is run here.
    """
    defaults = {rep.scope.symbol: rep.builds[0] for rep in reports}
    if sum(winners[symbol] is not default for symbol, default in defaults.items()) < 2:
        return winners
    return winners if verify.combined(linker, winners, verification, cases).ok else defaults


def selected(
    mode: Mode,
    program: Program,
    reports: list[ScopeReport],
    verification: Verification | None,
    linker: Linker,
    matrix: Matrix,
    manifest: Manifest | None,
    running: dict[str, int] | None,
    *,
    finite_inputs: bool,
    time_locally: bool,
    deadline: float | None = None,
) -> tuple[dict[str, Build], Timings | None, Predictions | None]:
    """Select winning builds for every scope according to ``mode``.

    :param mode: Execution mode (``REFERENCE``, ``SPECULATIVE``, or ``PROFILE``).
    :param program: Outlined program.
    :param reports: Per-scope build reports.
    :param verification: Candidate verification verdicts, if run.
    :param linker: Program linker for building timed executables.
    :param matrix: Configuration matrix.
    :param manifest: Optional benchmark manifest.
    :param running: Optional concrete runtime sizes for speculative ranking.
    :param finite_inputs: Whether inputs are declared finite.
    :param time_locally: Whether profile mode should time candidates locally.
    :param deadline: Optional monotonic clock deadline for local timing.
    :return: Tuple ``(winners, timings, predictions)``.
    """
    if mode == Mode.REFERENCE:  # the reference is what every other build is verified against
        return {r.scope.symbol: r.builds[0] for r in reports}, None, None
    if mode == Mode.SPECULATIVE:
        if verification is None:
            raise ValueError("speculative mode picks among verified builds, and nothing was verified")
        known = known_sizes(program, running)
        sizes = known if known is not None else roofline_sizes(program, manifest, matrix)
        predicted = predict.predictions(reports, matrix, sizes, known is not None)
        return predicted_winners(reports, verification, predicted, matrix, finite_inputs=finite_inputs), None, predicted
    if verification is not None and manifest is not None and time_locally:
        timings = timing.time_program(linker, reports, verification, manifest, deadline)
        return timed_winners(reports, timings), timings, None
    return {}, None, None


def generate(
    sdfg: dace.SDFG,
    out: pathlib.Path,
    *,
    manifest: Manifest | None = None,
    matrix: Matrix | None = None,
    finite_inputs: bool = False,
    time_locally: bool = True,
    deadline: float | None = None,
    mode: Mode = Mode.PROFILE,
    running: dict[str, int] | None = None,
    sources: Mapping[str, pathlib.Path] | None = None,
) -> Result:
    """Outline ``sdfg`` into scopes, sweep and verify candidates, select winners, and write ``report.md`` under ``out``.

    :param sdfg: Input DaCe SDFG to optimize per scope.
    :param out: Output directory for builds, reports, and linked ``best/`` artifacts.
    :param manifest: Benchmark manifest supplying sizes, domains, and tolerances (required for ``PROFILE`` mode).
    :param matrix: Optional configuration matrix overriding the shipped ``configuration_matrix.toml``.
    :param finite_inputs: If ``True``, assume inputs contain no NaN/Inf, enabling relaxed FP levels.
    :param time_locally: If ``True``, run local timing in ``PROFILE`` mode; set ``False`` when timing externally.
    :param deadline: Optional monotonic timestamp after which remaining scopes are left untimed.
    :param mode: Selection mode (:class:`~alloy.report.Mode`): ``PROFILE``, ``SPECULATIVE``, or ``REFERENCE``.
    :param running: Optional concrete symbol sizes at which speculative mode ranks builds (including serial builds).
    :param sources: Optional mapping from scope symbol to edited C/C++ translation-unit path.
    :return: Structured :class:`Result` containing scope reports, verdicts, timings/predictions, winners, and advice.
    :raises NothingToGenerate: If ``sdfg`` contains no top-level scope to outline.
    :raises NotAScope: If ``sources`` references an unknown scope symbol.
    :raises Unverifiable: If ``SPECULATIVE`` mode has no manifest and cannot derive inputs.
    :raises ValueError: If ``PROFILE`` mode is requested without a manifest.
    """
    matrix = matrix or configuration_matrix.load()
    program = scopes.outline(sdfg, matrix.libm_calls)
    if not program.scopes:
        raise NothingToGenerate(f"{sdfg.name}: no top-level loop nest to outline, so Alloy has nothing to generate")
    if manifest is None and mode == Mode.PROFILE:
        raise ValueError(f"{sdfg.name}: profile mode times at declared sizes, so it needs a manifest")
    if unknown := sorted(set(sources or {}) - {scope.symbol for scope in program.scopes}):
        symbols = ", ".join(scope.symbol for scope in program.scopes)
        raise NotAScope(f"{', '.join(unknown)}: no scope of {sdfg.name} has that symbol; its scopes: {symbols}")
    # the reference build alone needs no check: every other build is verified against it
    cases = None if mode == Mode.REFERENCE and manifest is None else test_cases(program, manifest)
    out.mkdir(parents=True, exist_ok=True)
    declared = ranges.declared(manifest.spec.init.domains) if manifest is not None and manifest.spec.init else {}
    reports = sweep.run(
        program,
        matrix,
        out,
        finite_inputs=finite_inputs,
        ranges=declared,
        sources=sources,
        reference_only=mode == Mode.REFERENCE,
    )
    best, commands, picked = None, None, None
    verification = verify.verify(program, matrix, reports, cases, out) if cases is not None else None
    linker = Linker(program, matrix, out)
    winners, timings, predicted = selected(
        mode, program, reports, verification, linker, matrix, manifest, running,
        finite_inputs=finite_inputs, time_locally=time_locally, deadline=deadline,
    )  # fmt: skip
    if mode == Mode.SPECULATIVE and verification is not None and cases is not None:
        winners = verified_together(reports, winners, linker, verification, cases)
    if winners:
        picked = {symbol: b.name for symbol, b in winners.items()}
        best = linker.write_best(winners)
        commands = linker.commands(best)
    verdicts = verification.verdicts if verification else {}
    host_isas = matrix.host_isas(machine.cpu_flags())
    advice = guidance.guidance(reports, verdicts, winners, host_isas, finite_inputs=finite_inputs)
    report.write(program, reports, matrix, out, verification, timings, commands, predicted, picked, advice)
    return Result(program, reports, verification, timings, best, out / "report.md", predicted, winners, advice)
