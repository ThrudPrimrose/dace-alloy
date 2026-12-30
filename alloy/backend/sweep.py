# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build every candidate of every scope of an outlined program."""

import pathlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from alloy import machine
from alloy.backend import intrinsics
from alloy.backend.build import Build, compile_source, deduplicated, write_source
from alloy.backend.candidates import Candidate, RenderKey, one_factor_at_a_time
from alloy.configuration_matrix import Matrix
from alloy.frontend.scopes import Program, Scope
from alloy.heuristics import prune
from alloy.heuristics.ranges import Interval


@dataclass(slots=True, frozen=True)
class ScopeReport:
    """A scope's builds in candidate order, the candidates pruned before building with their reasons, and what the
    intrinsic-tasklet axis built for it or why nothing (:attr:`intrinsics.Offer.note`)."""

    scope: Scope
    builds: tuple[Build, ...]
    pruned: tuple[prune.Pruned, ...] = ()
    intrinsics: str = ""


def reference_of(defaults: list[Build]) -> Build:
    """The first of the compilers' ``defaults`` that compiled: the reference every other candidate is judged against
    (a C++ tasklet cannot render in the C default, and the C++ default then carries the scope). A candidate that
    rounds differently never stands in for it, so a scope whose defaults all fail raises with their errors."""
    reference = next((b for b in defaults if b.archive is not None), None)
    if reference is None:
        errors = "\n".join(f"{b.name}: {b.error}" for b in defaults)
        raise RuntimeError(f"no default build compiled, so nothing can be verified:\n{errors or 'empty sweep'}")
    return reference


def run(
    program: Program,
    matrix: Matrix,
    out: pathlib.Path,
    *,
    finite_inputs: bool = False,
    ranges: Mapping[str, Interval] | None = None,
    sources: Mapping[str, pathlib.Path] | None = None,
    reference_only: bool = False,
) -> list[ScopeReport]:
    """Build every candidate of every scope under ``out/scopes/<symbol>`` in three stages: each compiler's default,
    then every cell that sets no vector width or tail, then the vector cells; each stage minus what :func:`prune.prune`
    rules out given the builds before it. Rendered in turn (the codegen
    knobs are process-wide DaCe config), compiled in parallel (:func:`machine.compile_jobs`), duplicates marked in
    candidate order.

    ``sources`` maps a scope symbol to a translation unit that replaces its rendering (an agent's edit of
    ``best/scopes/<symbol>.c``): the scope's reference stays its rendered default, the one build every other is
    verified against, and every candidate of the unit's language compiles the unit as ``agent_<candidate>``.
    ``reference_only`` builds each compiler's default and keeps the reference alone."""
    host_isas = matrix.host_isas(machine.cpu_flags())
    with ThreadPoolExecutor(max_workers=machine.compile_jobs()) as pool:
        return [
            swept_scope(scope, matrix, out / "scopes" / scope.symbol, pool, host_isas, finite_inputs=finite_inputs,
                        ranges=ranges, source=(sources or {}).get(scope.symbol), reference_only=reference_only)
            for scope in program.scopes
        ]  # fmt: skip


def swept_scope(
    scope: Scope,
    matrix: Matrix,
    folder: pathlib.Path,
    pool: ThreadPoolExecutor,
    host_isas: tuple[str, ...],
    *,
    finite_inputs: bool,
    ranges: Mapping[str, Interval] | None,
    source: pathlib.Path | None,
    reference_only: bool,
) -> ScopeReport:
    """One scope's builds in the three stages of :func:`run` under ``folder``; ``source`` is an edited translation
    unit in place of the scope's rendering."""
    renders: dict[RenderKey, pathlib.Path] = {}
    texts: dict[tuple[str, str], pathlib.Path] = {}

    def built(cands: list[Candidate]) -> list[Build]:
        sources = [write_source(scope, cand, matrix, folder, renders, texts) for cand in cands]
        return list(pool.map(lambda s, c: compile_source(s, c, matrix), sources, cands))

    offered = intrinsics.offer(matrix, scope.sdfg, host_isas)
    candidates = one_factor_at_a_time(matrix, scope, finite_inputs=finite_inputs, offer=offered)
    facts = prune.facts(scope, ranges)
    natives = [c for c in candidates if prune.is_native(c)]
    first = dict(zip(natives, built(natives), strict=True))
    reference = reference_of(list(first.values()))
    if reference_only:
        return ScopeReport(scope, (reference,))
    if source is not None:
        once: dict[str, str] = {}
        builds = edited(reference, candidates, source, matrix, folder, pool)
        return ScopeReport(scope, tuple(deduplicated(b, once) for b in builds))
    # the cells that may make a loop vectorize (an emission form, an FP level, a rung) are built before the vector
    # cells are pruned, so "nothing vectorizes" reads every one of them
    plain = [c for c in candidates if c not in first and not prune.is_vector_cell(c)]
    kept, pruned = prune.prune(plain, matrix, facts, list(first.values()), host_isas)
    second = dict(zip(kept, built(kept), strict=True))
    vector = [c for c in candidates if c not in first and prune.is_vector_cell(c)]
    kept, pruned_vector = prune.prune(vector, matrix, facts, [*first.values(), *second.values()], host_isas)
    later = second | dict(zip(kept, built(kept), strict=True))
    pruned = pruned + pruned_vector
    seen: dict[str, str] = {}
    others = [first.get(c) or later[c] for c in candidates if (c in first or c in later) and c != reference.candidate]
    kept_builds = tuple(deduplicated(b, seen) for b in [reference, *others])
    return ScopeReport(scope, kept_builds, tuple(pruned), offered.note)


def edited(
    reference: Build,
    candidates: list[Candidate],
    unit: pathlib.Path,
    matrix: Matrix,
    folder: pathlib.Path,
    pool: ThreadPoolExecutor,
) -> list[Build]:
    """``reference``, then ``unit`` compiled by every candidate of its language (by suffix), named ``agent_<name>``."""
    language = next((n for n, lang in matrix.languages.items() if f".{lang.suffix}" == unit.suffix), None)
    if language is None:
        raise ValueError(f"{unit.name}: no language of the matrix has the suffix {unit.suffix!r}")
    source = folder / "agent" / "variants" / unit.name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(unit.read_bytes())
    own = [c for c in candidates if c.language == language and not c.intrinsic]  # a tasklet renders, not an edit
    builds = pool.map(lambda c: compile_source(source, c, matrix), own)
    return [reference, *(replace(b, name=f"agent_{b.name}") for b in builds)]
