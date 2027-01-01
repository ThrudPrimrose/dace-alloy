# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Advice for scopes that Alloy left slow. It says why a scope is slow and how to finish it by hand.

:func:`alloy.isa.hints.advice` writes the advice for the widest ISA of this machine and the scope's float type.
"""

from collections.abc import Mapping

from dace import dtypes

from alloy.backend.build import Build
from alloy.backend.sweep import ScopeReport
from alloy.configuration_matrix import Matrix
from alloy.evaluate.verify import Verdict
from alloy.frontend.scopes import Scope
from alloy.isa.hints import advice
from alloy.isa.mathkernels import level_for
from alloy.isa.table import load

__all__ = ["advisable_isa", "guidance", "scope_dtype", "scope_reason"]

#: The ISA table covers these matrix ISAs; AVX-512 at 256 bits has no hints of its own.
ADVISED = ("avx512", "avx2", "sve", "neon")


def scope_reason(rep: ScopeReport, verdicts: Mapping[str, Verdict], winner: Build | None, matrix: Matrix) -> str:
    """Determine why a scope may benefit from manual optimization, or return ``""`` if none applies.

    :param rep: Scope build report.
    :param verdicts: Candidate verification verdicts for the scope.
    :param winner: Selected winning build, if any.
    :param matrix: Configuration matrix the builds come from.
    :return: Human-readable reason string, or ``""``.
    """
    built = [b for b in rep.builds if not b.error]
    if not built:
        first = rep.builds[0].error.splitlines()[0] if rep.builds else "no candidate"
        return f"every candidate failed to build: {first}"
    if verdicts and not any(verdicts[b.name].ok for b in built if b.name in verdicts):
        return "no candidate passed verification, so the chosen build falls back to the matrix default"
    # remarks count the auto-vectorizer's loops only: explicit vector code may leave it none
    if winner is not None and winner.remarks.vectorized == 0 and not winner.candidate.explicit(matrix):
        missed = f": {winner.remarks.missed[0]}" if winner.remarks.missed else ""
        return f"the chosen build vectorized no loop{missed}"
    if rep.scope.calls_libm:
        return "the scope calls libm: an inlined kernel replaces the call and its spills"
    return ""


def scope_dtype(scope: Scope) -> str:
    """Infer the default floating-point lane type (``"f32"`` or ``"f64"``) for ``scope``.

    :param scope: Outlined scope.
    :return: ``"f32"`` if only 32-bit floats appear, else ``"f64"``.
    """
    floats = {desc.dtype for desc in scope.sdfg.arrays.values()}
    return "f32" if dtypes.float32 in floats and dtypes.float64 not in floats else "f64"


def advisable_isa(host_isas: tuple[str, ...]) -> str | None:
    """Return the widest ISA in ``host_isas`` supported by the intrinsic hint table.

    :param host_isas: Available host ISAs.
    :return: ISA name, or ``None`` if none is supported.
    """
    return next((isa for isa in ADVISED if isa in host_isas), None)


def guidance(
    reports: list[ScopeReport],
    verdicts: Mapping[str, Mapping[str, Verdict]],
    winners: Mapping[str, Build],
    host_isas: tuple[str, ...],
    matrix: Matrix,
    *,
    finite_inputs: bool = False,
) -> dict[str, str]:
    """Generate manual optimization advice for scopes left unvectorized or calling ``libm``.

    :param reports: Per-scope build reports.
    :param verdicts: Per-scope candidate verification verdicts.
    :param winners: Selected winning builds per scope symbol.
    :param host_isas: Available host ISAs.
    :param matrix: Configuration matrix the builds come from.
    :param finite_inputs: Whether inputs are declared finite.
    :return: Mapping from scope symbol to rendered advice text.
    """
    isa = advisable_isa(host_isas)
    if isa is None:
        return {}
    table = load()
    texts = {}
    for rep in reports:
        symbol = rep.scope.symbol
        reason = scope_reason(rep, verdicts.get(symbol, {}), winners.get(symbol), matrix)
        if reason:
            winner = winners.get(symbol)
            fp_level = winner.candidate.fp_level if winner is not None else ""
            level = level_for(fp_level, finite_inputs=finite_inputs)
            texts[symbol] = advice(reason, rep.scope.sdfg, isa, scope_dtype(rep.scope), table, level)
    return texts
