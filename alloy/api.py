# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Alloy's main entry point. :func:`generate` takes an SDFG and picks the best build of each scope."""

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
from alloy.evaluate.verify import Verdict, Verification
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


class DefaultsFailed(RuntimeError):
    """The program of every scope's default build disagrees with DaCe's default build, so nothing is safe to link."""


@dataclass(slots=True, frozen=True)
class Result:
    """What :func:`generate` returns.

    ``verification``, ``timings`` and ``best`` are ``None`` when nothing was checked, timed or linked.
    ``predictions`` is ``None`` outside speculative mode.
    """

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


def check_running(program: Program, manifest: Manifest | None, running: dict[str, int]) -> None:
    """Refuse ``running`` sizes that leave out a size of the program or name an unknown one.

    Without a manifest every free symbol counts. With one, only the sizes its presets declare count: any other symbol
    (a sparse array's count) follows the data, so the caller cannot name it.

    :param program: Outlined program.
    :param manifest: Optional manifest whose presets declare the sizes.
    :param running: Mapping of symbol names to runtime extents.
    :raises ValueError: If a size is missing or unknown.
    """
    original = program.original
    missing = set(original.free_symbols) - set(original.constants) - set(running)
    known = set(original.free_symbols) | set(original.constants)
    if manifest is not None:
        presets = manifest.spec.parameters.values()
        missing &= {name for sizes in presets for name, size in sizes.items() if isinstance(size, numbers.Integral)}
        known |= {name for sizes in presets for name in sizes}
    unknown = set(running) - known
    if missing or unknown:
        raise ValueError(
            f"{original.name}: running must give each size of the program: missing {sorted(missing)}, "
            f"unknown {sorted(unknown)}"
        )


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


def timed_winners(
    linker: Linker, reports: list[ScopeReport], timings: Timings, verification: Verification, manifest: Manifest
) -> tuple[dict[str, Build], str]:
    """Select each scope's fastest timed build, or every scope's default if the winners fail verification together.

    The defaults are checked against DaCe's default build before they replace the winners. A size whose rounding floor
    fills the tolerance (``ungradeable``) proves no program wrong, so there the defaults stay and the report says why.

    :param linker: Linker of the outlined program.
    :param reports: Per-scope build reports.
    :param timings: Whole-program and per-scope timing results.
    :param verification: Candidate verification results.
    :param manifest: Manifest the program was timed with.
    :return: Mapping from scope symbol to chosen :class:`~alloy.backend.build.Build`, and why the defaults run, empty
        when the winners stay.
    :raises DefaultsFailed: If the program of every scope's default fails too.
    """
    defaults = {rep.scope.symbol: rep.builds[0] for rep in reports}
    winners = {rep.scope.symbol: winning_build(rep, timings.winner(rep.scope.symbol)) for rep in reports}
    full = timings.program.variants["alloy_full"].verdict
    if full.ok:
        return winners, ""
    sizes = dict(timings.program.sizes)
    timed_defaults = all(winners[symbol] is default for symbol, default in defaults.items())
    verdict = full if timed_defaults else timing.defaults_verdict(linker, verification, manifest, sizes)
    if not verdict.ok and verdict.status != "ungradeable":
        raise DefaultsFailed(
            f"{linker.program.original.name}: the default build of every scope disagrees with DaCe's default build at "
            f"{sizes} ({failure(verdict)}), so Alloy links nothing. Compile the program with DaCe alone and report it"
        )
    return defaults, failure(full)


def failure(verdict: Verdict) -> str:
    return f"{verdict.status} {verdict.detail}".strip()


def verified_together(
    reports: list[ScopeReport],
    winners: dict[str, Build],
    linker: Linker,
    verification: Verification,
    cases: verify.Cases,
) -> tuple[dict[str, Build], str]:
    """``winners``, or every scope's default and the reason if the program that runs them all fails verification.

    One winner beside defaults is the program its own verification ran, so only a mix of two or more is run here.
    """
    defaults = {rep.scope.symbol: rep.builds[0] for rep in reports}
    if sum(winners[symbol] is not default for symbol, default in defaults.items()) < 2:
        return winners, ""
    verdict = verify.combined(linker, winners, verification, cases)
    return (winners, "") if verdict.ok else (defaults, failure(verdict))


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
) -> tuple[dict[str, Build], Timings | None, Predictions | None, str]:
    """The winning build of every scope under ``mode``, with the timings or predictions that ranked them, and why the
    defaults replaced the timed winners (empty when they did not)."""
    if mode == Mode.REFERENCE:  # the reference is what every other build is verified against
        return {r.scope.symbol: r.builds[0] for r in reports}, None, None, ""
    if mode == Mode.SPECULATIVE:
        if verification is None:
            raise ValueError("speculative mode picks among verified builds, and nothing was verified")
        known = known_sizes(program, running)
        sizes = known if known is not None else roofline_sizes(program, manifest, matrix)
        predicted = predict.predictions(reports, matrix, sizes, known is not None)
        picks = predicted_winners(reports, verification, predicted, matrix, finite_inputs=finite_inputs)
        return picks, None, predicted, ""
    if mode == Mode.PROFILE and verification is not None and manifest is not None and time_locally:
        timings = timing.time_program(linker, reports, verification, manifest, deadline)
        winners, fallback = timed_winners(linker, reports, timings, verification, manifest)
        return winners, timings, None, fallback
    return {}, None, None, ""


def edited_units(folder: pathlib.Path) -> list[pathlib.Path]:
    """Each ``scopes/<symbol>.c`` or ``.cpp`` of an edited ``best/`` folder, in name order.

    :raises ValueError: If a scope has both a ``.c`` and a ``.cpp`` unit.
    """
    units = sorted(unit for unit in (folder / "scopes").glob("*") if unit.suffix in (".c", ".cpp"))
    symbols = [unit.stem for unit in units]
    if twice := sorted({symbol for symbol in symbols if symbols.count(symbol) > 1}):
        raise ValueError(f"{folder}: {', '.join(twice)} has a .c and a .cpp unit: delete the one you did not edit")
    return units


def check_request(
    program: Program,
    mode: Mode,
    manifest: Manifest | None,
    running: dict[str, int] | None,
    sources: Mapping[str, pathlib.Path] | None,
) -> None:
    """Refuse a :func:`generate` call that cannot succeed, before anything is built."""
    name = program.original.name
    if not program.scopes:
        raise NothingToGenerate(f"{name}: no top-level loop nest to outline, so Alloy has nothing to generate")
    if manifest is None and mode == Mode.PROFILE:
        raise ValueError(f"{name}: profile mode times at declared sizes, so it needs a manifest")
    if unknown := sorted(set(sources or {}) - {scope.symbol for scope in program.scopes}):
        symbols = ", ".join(scope.symbol for scope in program.scopes)
        raise NotAScope(f"{', '.join(unknown)}: no scope of {name} has that symbol; its scopes: {symbols}")
    if mode == Mode.SPECULATIVE and running is not None:
        check_running(program, manifest, running)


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
    """Pick the best build of each scope in ``sdfg`` and write them with a report to ``out``.

    Alloy splits the SDFG into scopes, builds the candidates and verifies them. ``mode`` decides how it picks a winner.
    Read ``out/report.md`` first.

    :param sdfg: Input DaCe SDFG to optimize per scope.
    :param out: Output directory for builds, reports, and linked ``best/`` artifacts.
    :param manifest: Benchmark manifest supplying sizes, domains, and tolerances (required for ``PROFILE`` mode).
    :param matrix: Optional configuration matrix overriding the shipped ``configuration_matrix.toml``.
    :param finite_inputs: If ``True``, assume inputs contain no NaN/Inf, enabling relaxed FP levels.
    :param time_locally: If ``True``, run local timing in ``PROFILE`` mode; set ``False`` when timing externally.
    :param deadline: Optional monotonic timestamp after which remaining scopes are left untimed.
    :param mode: Selection mode (:class:`~alloy.mode.Mode`): ``PROFILE``, ``SPECULATIVE``, ``REFERENCE``, or
        ``VERIFIED``, which times and links nothing.
    :param running: Optional concrete symbol sizes at which speculative mode ranks builds (including serial builds).
        They must give each size of the program.
    :param sources: Optional mapping from scope symbol to edited C/C++ translation-unit path.
    :return: Structured :class:`Result` containing scope reports, verdicts, timings/predictions, winners, and advice.
    :raises NothingToGenerate: If ``sdfg`` contains no top-level scope to outline.
    :raises NotAScope: If ``sources`` references an unknown scope symbol.
    :raises Unverifiable: If ``SPECULATIVE`` mode has no manifest and cannot derive inputs.
    :raises DefaultsFailed: If ``PROFILE`` mode finds that the scopes' default builds disagree with DaCe's own build.
    :raises ValueError: If ``PROFILE`` mode is requested without a manifest, or ``running`` misses a size in
        ``SPECULATIVE`` mode.
    """
    matrix = matrix or configuration_matrix.load()
    program = scopes.outline(sdfg, matrix.libm_calls)
    check_request(program, mode, manifest, running, sources)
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
    winners, timings, predicted, fallback = selected(
        mode, program, reports, verification, linker, matrix, manifest, running,
        finite_inputs=finite_inputs, time_locally=time_locally, deadline=deadline,
    )  # fmt: skip
    if mode == Mode.SPECULATIVE and verification is not None and cases is not None:
        winners, fallback = verified_together(reports, winners, linker, verification, cases)
    if winners:
        picked = {symbol: b.name for symbol, b in winners.items()}
        best = linker.write_best(winners)
        commands = linker.commands(best)
    verdicts = verification.verdicts if verification else {}
    host_isas = matrix.host_isas(machine.cpu_flags())
    advice = guidance.guidance(reports, verdicts, winners, host_isas, matrix, finite_inputs=finite_inputs)
    report.write(
        mode, program, reports, matrix, out, verification, timings, commands, predicted, picked, advice, fallback
    )
    return Result(program, reports, verification, timings, best, out / "report.md", predicted, winners, advice)
