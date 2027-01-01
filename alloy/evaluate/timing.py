# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Time the verified candidates of every scope inside the whole program, then alloy-full (every scope's winner)
against DaCe's default CPU codegen. The variants of one comparison run in one child on one set of buffers, alternating
forward and reversed order, at sizes that keep the working set out of cache (``docs/design.rst``, Picking the Winner)."""

import ctypes
import dataclasses
import math
import pathlib
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import dace
import numpy as np
import pydantic.dataclasses
import scipy.stats
from dace.codegen.compiled_sdfg import CompiledSDFG

from alloy import machine
from alloy.backend.build import Build
from alloy.backend.sweep import ScopeReport
from alloy.evaluate.link import Linker
from alloy.evaluate.verify import (
    CALL_TIMEOUT_S,
    Children,
    Reference,
    Verdict,
    Verification,
    accumulation_length,
    in_child,
    judge,
)
from alloy.frontend import inputs
from alloy.frontend.inputs import Draw, Grading, Manifest
from alloy.frontend.scopes import Program
from alloy.records import RECORD, Parameters, dumped_json, validated_json

REFERENCE = "reference"


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class Measured:
    """Median seconds of one variant with its 95% CI (NaN when its outputs failed at this size), and that verdict."""

    median: float
    low: float
    high: float
    verdict: Verdict


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class ScopeTiming:
    """One scope's variants screened at ``screen_sizes`` and re-timed at ``final_sizes``, and the variant that won."""

    screen: dict[str, Measured]
    final: dict[str, Measured]
    winner: str
    screen_sizes: Parameters
    final_sizes: Parameters


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class ProgramTiming:
    """alloy-full and DaCe's default codegen timed on the whole program at ``sizes``."""

    variants: dict[str, Measured]
    sizes: Parameters


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class Timings:
    """Every scope's timing (a scope past the deadline has none), and alloy-full against DaCe's default codegen."""

    scopes: dict[str, ScopeTiming]
    program: ProgramTiming

    def winner(self, symbol: str) -> str:
        """The scope's timed winner, the reference for a scope left untimed."""
        return self.scopes[symbol].winner if symbol in self.scopes else REFERENCE


class ReferenceFailed(RuntimeError):
    """The reference crashed or timed out at a timing size: no variant can be judged or timed there."""


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class ScreenSettings:
    """What a screened time and verdict depend on besides the program and the sizes."""

    reps: int
    cpus: tuple[int, ...]
    grading: Grading


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class FinalSettings:
    """What a scope's finished timing depends on besides its screen; ``sizes`` are those it was asked to run at."""

    reps: int
    cpus: tuple[int, ...]
    top: int
    sizes: Parameters


@pydantic.dataclasses.dataclass(slots=True, frozen=True, config=RECORD)
class Checkpoint:
    """``timing/<symbol>.json``: the variants screened so far at ``sizes`` under ``settings``, each with the
    ``alloy.stamp`` of the program it timed, and the scope's finished timing with its settings once there is one. A
    resumed run times only the variants not in it, and nothing measured under other settings counts."""

    sizes: Parameters
    settings: ScreenSettings
    stamps: dict[str, str]
    screen: dict[str, Measured]
    timing: ScopeTiming | None = None
    final_settings: FinalSettings | None = None


@dataclass(slots=True, frozen=True)
class Variants:
    """Programs compared on one input, the first being the reference. ``symbol`` names the scope whose wrapper is
    read, or is empty to time the whole call."""

    folders: dict[str, pathlib.Path]
    tolerances: dict[str, str]
    symbol: str
    outputs: tuple[str, ...]
    nondeterministic: frozenset[str]
    grading: Grading


#: The two-sided 95% quantile of the standard normal distribution.
Z_95 = float(scipy.stats.norm.ppf(0.975))


def median_ci(samples: list[float]) -> tuple[float, float, float]:
    """Median and its distribution-free 95% CI from order statistics (Hoefler and Belli, SC'15)."""
    s, n = sorted(samples), len(samples)
    spread = Z_95 * math.sqrt(n)
    low, high = max(math.floor((n - spread) / 2), 1), min(math.ceil(1 + (n + spread) / 2), n)
    return statistics.median(s), s[low - 1], s[high - 1]


#: The most a size is scaled; past it a goal counts as unreachable.
MAX_GROWTH = 1 << 24


def parsed_containers(containers: Iterable[dace.data.Data]) -> tuple[tuple[Any, frozenset[str], int], ...]:
    return tuple(
        (
            d.total_size,
            frozenset(str(s) for s in dace.symbolic.pystr_to_symbolic(str(d.total_size)).free_symbols),
            d.dtype.bytes,
        )
        for d in containers
    )


def bytes_of_parsed(parsed: tuple[tuple[Any, frozenset[str], int], ...], sizes: Parameters) -> int:
    numeric: dict[dace.symbol | str, int | float] = {
        n: v for n, v in sizes.items() if isinstance(v, int | float) and not isinstance(v, bool)
    }
    return sum(
        int(dace.symbolic.evaluate(total_size, numeric)) * elem_bytes
        for total_size, syms, elem_bytes in parsed
        if syms <= numeric.keys()
    )


def bytes_at(containers: Iterable[dace.data.Data], sizes: Parameters) -> int:
    """Bytes of those of ``containers`` whose size ``sizes`` decides."""
    return bytes_of_parsed(parsed_containers(containers), sizes)


def footprint(sdfg: dace.SDFG, sizes: Parameters) -> int:
    """Bytes of the containers of ``sdfg`` whose size ``sizes`` decides, transients included."""
    return bytes_at(sdfg.arrays.values(), sizes)


def sized(sdfg: dace.SDFG, program: dace.SDFG, base: dict[str, int], target: float, cap: float) -> dict[str, int]:
    """``base`` with the array-extent symbols of ``sdfg`` scaled by the smallest factor that makes ``sdfg`` touch
    ``target`` bytes, but no further than ``program`` touching ``cap`` bytes: the symbols are shared, so a scope
    that touches one vector would otherwise grow the program's other arrays without bound."""
    extents = {str(s) for d in sdfg.arrays.values() if not d.transient for s in d.free_symbols} & base.keys()
    if not extents:
        return base

    def scaled(factor: float) -> dict[str, int]:
        return {k: max(1, round(v * factor)) if k in extents else v for k, v in base.items()}

    def reaching(g: dace.SDFG, goal: float) -> float:
        parsed = parsed_containers(g.arrays.values())
        low, high = 0.0, 1.0
        while bytes_of_parsed(parsed, scaled(high)) < goal:
            high *= 2
            if high > MAX_GROWTH:  # the extents do not reach this goal: it does not bound the factor
                return math.inf
        for _ in range(40):
            mid = (low + high) / 2
            low, high = (mid, high) if bytes_of_parsed(parsed, scaled(mid)) < goal else (low, mid)
        return high

    factor = min(reaching(sdfg, target), reaching(program, cap))
    return base if math.isinf(factor) else scaled(factor)


def preset_size(sdfg: dace.SDFG, program: dace.SDFG, manifest: Manifest, cap_factor: float) -> dict[str, int]:
    """The largest preset by ``sdfg``'s footprint among those whose program fits ``cap_factor`` x the largest cache
    and the memory :func:`machine.timing_memory_cap` leaves (the smallest program when none fits)."""
    cap = min(cap_factor * machine.largest_cache_bytes(), machine.timing_memory_cap())
    presets = inputs.presets(manifest)
    if not presets:
        raise ValueError(f"{manifest.path}: no fixed size preset to time at")
    fits = [s for s in presets if footprint(program, s) <= cap] or [min(presets, key=lambda s: footprint(program, s))]
    return max(fits, key=lambda s: footprint(sdfg, s))


def stage_sizes(
    sdfg: dace.SDFG, program: dace.SDFG, manifest: Manifest, factor: float, cap_factor: float, *, grow_only: bool
) -> dict[str, int]:
    """The largest preset (among those whose program fits ``cap_factor`` x the largest cache, and the memory
    :func:`machine.timing_memory_cap` leaves) scaled to ``factor`` x the largest cache. With ``grow_only``, only when
    it is smaller."""
    cache = machine.largest_cache_bytes()
    cap = min(cap_factor * cache, machine.timing_memory_cap())
    base = preset_size(sdfg, program, manifest, cap_factor)
    target = factor * cache
    if grow_only and footprint(sdfg, base) >= target:
        return base
    return inputs.constrained(manifest, sized(sdfg, program, base, target, cap)) or base


def clock(program: CompiledSDFG, symbol: str) -> Callable[[], float]:
    fn: Callable[[], float] | None = program.get_exported_function(f"alloy_seconds_{symbol}", ctypes.c_double)
    if fn is None:
        raise RuntimeError(f"{program.filename} has no timer for {symbol}")
    return fn


def time_variants(folders: list[str], symbol: str, args: dict[str, Any], reps: int) -> list[list[float]]:
    """In a child: one warmup, then ``reps`` rounds calling every variant on the same buffers, reversed every other
    round. Every array is reset before each call. Seconds per variant, from the scope timer or the whole call."""
    from dace.codegen import compiler

    programs = [compiler.load_precompiled_sdfg(f) for f in folders]
    clocks = [clock(p, symbol) for p in programs] if symbol else []
    pristine = {k: np.array(v, copy=True) for k, v in args.items() if isinstance(v, np.ndarray)}
    buffers = {**args, **{k: v.copy() for k, v in pristine.items()}}
    times: list[list[float]] = [[] for _ in programs]
    order = list(range(len(programs)))
    for rep in range(reps + 1):
        for i in order if rep % 2 == 0 else order[::-1]:
            for k, v in pristine.items():
                np.copyto(buffers[k], v)
            start = time.perf_counter()
            programs[i](**buffers)
            elapsed = time.perf_counter() - start
            if rep:
                times[i].append(clocks[i]() if clocks else elapsed)
    return times


def check(variants: Variants, draw: Draw, length: int) -> dict[str, Verdict]:
    """Every variant's outputs on ``draw`` against the first variant's, each in its own child, so a crash is a verdict."""
    with Children() as children:
        pending = {name: children.submit(folder, draw, variants.outputs) for name, folder in variants.folders.items()}
        first_name = next(iter(pending))
        first = pending.pop(first_name).result()
        if isinstance(first, str):
            raise ReferenceFailed(f"the reference crashed at {draw.sizes}: {first}")
        ref = Reference([first[0]], variants.nondeterministic, variants.grading)
        verdicts = {first_name: Verdict("exact")}  # judged against itself a nondeterministic output would fail its band
        for name in list(pending):  # judged in turn, so each variant's outputs go before the next
            verdicts[name] = judge(variants.tolerances[name], ref, [pending.pop(name).result()], [length])
        return verdicts


def measure(variants: Variants, draw: Draw, length: int, cpus: tuple[int, ...], reps: int) -> dict[str, Measured]:
    """Check every variant at ``draw``'s size, then time the passing ones together on ``cpus``."""
    verdicts = check(variants, draw, length)
    passing = [name for name in variants.folders if verdicts[name].ok]
    args = {**draw.values, **draw.sizes}
    times = timed(variants, passing, args, cpus, reps) if passing else None
    if isinstance(times, str):  # one variant crashed mid-round: find it, the others keep their times
        separate = {name: timed(variants, [name], args, cpus, reps) for name in passing}
        verdicts |= {n: Verdict("crashed", detail=t) for n, t in separate.items() if isinstance(t, str)}
        if not verdicts[passing[0]].ok:
            raise ReferenceFailed(f"timing {variants.symbol or 'the program'} failed: {verdicts[passing[0]].detail}")
        measured = {n: Measured(*median_ci(t[0]), verdicts[n]) for n, t in separate.items() if not isinstance(t, str)}
    else:
        measured = {name: Measured(*median_ci(t), verdicts[name]) for name, t in zip(passing, times or [], strict=True)}
    return {name: measured.get(name, Measured(math.nan, math.nan, math.nan, v)) for name, v in verdicts.items()}


def timed(
    variants: Variants, names: list[str], args: dict[str, Any], cpus: tuple[int, ...], reps: int
) -> list[list[float]] | str:
    """``names`` timed together in the one running child: the whole memory, and one call's budget per timed call."""
    timeout = CALL_TIMEOUT_S * (reps + 1) * len(names)
    timed: list[list[float]] | str = in_child(
        time_variants, ([str(variants.folders[n]) for n in names], variants.symbol, args, reps), cpus, 1.0, timeout
    )
    return timed


def band_compared(program: Program, verification: Verification, outputs: tuple[str, ...]) -> frozenset[str]:
    """The outputs a timing size compares by band: those the draws saw change, or all of a program that reduces, whose
    sums can round alike on every small draw and still differ at a size past them."""
    return frozenset(outputs) if any(s.has_reduction for s in program.scopes) else verification.nondeterministic


def stamp_of(folder: pathlib.Path) -> str:
    """The ``alloy.stamp`` :meth:`Linker.compile` left in a program's folder, empty for a program without one."""
    stamp = folder / "alloy.stamp"
    return stamp.read_text() if stamp.is_file() else ""


def resumed(path: pathlib.Path, sizes: Parameters, settings: ScreenSettings, stamps: dict[str, str]) -> Checkpoint:
    """The checkpoint at ``path`` cut to the variants whose program is unchanged, or an empty one at ``sizes`` when
    there is none or it was measured at other sizes or settings."""
    empty = Checkpoint(sizes, settings, {}, {})
    if not path.is_file():
        return empty
    kept = validated_json(Checkpoint, path)
    if dict(kept.sizes) != dict(sizes) or kept.settings != settings:
        return empty
    same = [n for n in kept.screen if stamps.get(n) and kept.stamps.get(n) == stamps[n]]
    timing = kept.timing if set(same) == set(stamps) else None
    screen = {n: kept.screen[n] for n in same}
    return Checkpoint(sizes, settings, {n: stamps[n] for n in same}, screen, timing, kept.final_settings)


def screened(
    variants: Variants, draw: Draw, length: int, cpus: tuple[int, ...], reps: int, chunk: int, path: pathlib.Path,
    deadline: float | None,
) -> Checkpoint | None:  # fmt: skip
    """Every variant screened in chunks of the reference and ``chunk`` candidates, each chunk saved to ``path`` as it
    finishes. ``None`` when ``deadline`` passes first."""
    stamps = {n: stamp_of(f) for n, f in variants.folders.items()}
    settings = ScreenSettings(reps, cpus, variants.grading)
    done = resumed(path, draw.sizes, settings, stamps)
    left = [n for n in variants.folders if n != REFERENCE and n not in done.screen]
    # a scope with no candidate left still screens its reference once
    starts = range(0, len(left), chunk) if left else range(int(REFERENCE not in done.screen))
    for start in starts:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        part = [REFERENCE, *left[start : start + chunk]]
        measured = measure(
            dataclasses.replace(variants, folders={n: variants.folders[n] for n in part}), draw, length, cpus, reps
        )
        screen = {**done.screen, **measured}
        done = Checkpoint(draw.sizes, settings, {n: stamps[n] for n in screen}, screen)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumped_json(done))
    return done


def time_scope(
    linker: Linker, rep: ScopeReport, verification: Verification, manifest: Manifest, deadline: float | None = None
) -> ScopeTiming | None:
    """Screen every verified distinct candidate, re-time the fastest on every core, and pick the winner: the
    fastest whose CI lies below the reference's, else the reference. The screen resumes from
    ``out/timing/<symbol>.json``. ``None`` when ``deadline`` passes before the scope is timed."""
    matrix, symbol = linker.matrix, rep.scope.symbol
    verified = [
        b
        for b in rep.builds[1:]
        if (symbol, b.name) in verification.programs and verification.verdicts[symbol][b.name].ok
    ]
    variants = Variants(
        {REFERENCE: verification.reference} | {b.name: verification.programs[symbol, b.name] for b in verified},
        {REFERENCE: "exact"} | {b.name: b.candidate.tolerance(matrix) for b in verified},
        symbol,
        manifest.outputs,
        band_compared(linker.program, verification, manifest.outputs),
        inputs.grading(manifest),
    )
    t, cores = matrix.timing, machine.physical_cores()
    original, cap = linker.program.original, t.max_program_cache_factor
    screen_sizes = stage_sizes(rep.scope.sdfg, original, manifest, t.screen_cache_factor, cap, grow_only=False)
    final_sizes = stage_sizes(rep.scope.sdfg, original, manifest, t.final_cache_factor, cap, grow_only=True)
    path, preset = linker.out / "timing" / f"{symbol}.json", preset_size(rep.scope.sdfg, original, manifest, cap)

    def screen_at(sizes: dict[str, int]) -> Checkpoint | None:
        draw, cpus = inputs.at(manifest, sizes), cores[: t.screen_cores]
        return screened(variants, draw, length(linker, sizes), cpus, t.screen_reps, t.screen_chunk, path, deadline)

    try:
        done = screen_at(screen_sizes)
    except ReferenceFailed:  # grown past what the reference runs (ls3df_scf's Lb 21 -> 54 timed out): the preset
        screen_sizes = final_sizes = preset
        done = screen_at(preset)
    if done is None:
        return None
    settings = FinalSettings(t.final_reps, cores, t.top, final_sizes)
    if done.timing is not None and done.final_settings == settings:
        return done.timing
    screen = {n: done.screen[n] for n in variants.folders}
    ranked = sorted((n for n in screen if n != REFERENCE and screen[n].verdict.ok), key=lambda n: screen[n].median)
    keep = [REFERENCE, *ranked[: t.top]]
    top = dataclasses.replace(variants, folders={n: variants.folders[n] for n in keep})
    try:
        final = measure(top, inputs.at(manifest, final_sizes), length(linker, final_sizes), cores, t.final_reps)
    except ReferenceFailed:
        final_sizes = preset
        final = measure(top, inputs.at(manifest, preset), length(linker, preset), cores, t.final_reps)
    timing = ScopeTiming(screen, final, winner_of(final, ranked[: t.top]), screen_sizes, final_sizes)
    path.write_text(dumped_json(dataclasses.replace(done, timing=timing, final_settings=settings)))
    return timing


def winner_of(final: dict[str, Measured], names: list[str]) -> str:
    """The fastest of ``names`` that passes and whose CI lies wholly below the reference's, else the reference."""
    clear = [n for n in names if final[n].verdict.ok and final[n].high < final[REFERENCE].low]
    return min(clear, key=lambda n: final[n].median, default=REFERENCE)


def length(linker: Linker, sizes: dict[str, int]) -> int:
    return accumulation_length(linker.program, sizes)


def time_program(
    linker: Linker,
    reports: list[ScopeReport],
    verification: Verification,
    manifest: Manifest,
    deadline: float | None = None,
) -> Timings:
    """Every scope's timing, then alloy-full against DaCe's default codegen on every core. A scope reached at or
    after ``deadline`` (``time.monotonic()``) is not timed and keeps its reference. The whole-program check runs
    regardless, since it guards the mix of FP levels."""
    scopes: dict[str, ScopeTiming] = {}
    for rep in reports:
        timing = time_scope(linker, rep, verification, manifest, deadline)
        if timing is None:
            break
        scopes[rep.scope.symbol] = timing
    winners = {
        rep.scope.symbol: winning_build(
            rep, scopes[rep.scope.symbol].winner if rep.scope.symbol in scopes else REFERENCE
        )
        for rep in reports
    }
    candidates = frozenset(b.candidate for b in winners.values())
    archives = {symbol: b.archive for symbol, b in winners.items() if b.archive}
    variants = against_default(linker, manifest, "alloy_full", linker.compile(archives, "alloy_full", candidates))
    t, original = linker.matrix.timing, linker.program.original
    sizes = stage_sizes(original, original, manifest, t.final_cache_factor, t.max_program_cache_factor, grow_only=True)
    cores = machine.physical_cores()
    try:
        program = measure(variants, inputs.at(manifest, sizes), length(linker, sizes), cores, t.final_reps)
    except ReferenceFailed:  # DaCe's default failed at the grown size: compare at the preset
        sizes = preset_size(original, original, manifest, t.max_program_cache_factor)
        program = measure(variants, inputs.at(manifest, sizes), length(linker, sizes), cores, t.final_reps)
    return Timings(scopes, ProgramTiming(program, sizes))


def against_default(linker: Linker, manifest: Manifest, name: str, folder: pathlib.Path) -> Variants:
    """The program in ``folder`` as variant ``name`` against DaCe's default codegen."""
    return Variants(
        {"dace_default": linker.compile_default(), name: folder},
        {"dace_default": "exact", name: "band"},
        "",
        manifest.outputs,
        frozenset(manifest.outputs),  # the scopes mix FP levels: compare every output by band
        inputs.grading(manifest),
    )


def defaults_verdict(linker: Linker, verification: Verification, manifest: Manifest, sizes: dict[str, Any]) -> Verdict:
    """The verdict at ``sizes`` on the program of every scope's default build against DaCe's default codegen."""
    variants = against_default(linker, manifest, "alloy_defaults", verification.reference)
    return check(variants, inputs.at(manifest, sizes), length(linker, sizes))["alloy_defaults"]


def winning_build(rep: ScopeReport, winner: str) -> Build:
    return rep.builds[0] if winner == REFERENCE else next(b for b in rep.builds if b.name == winner)
