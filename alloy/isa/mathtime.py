# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Times a math kernel on this host: nanoseconds per element of ``y[i] += f(x[i])`` over an array that fits the
first-level cache, for a kernel inlined in the loop, for the library calls the compiler makes of the same loop, and
for SLEEF's vector calls when SLEEF is installed. Every repetition is kept (``Timed.samples``), so a report can give
a confidence interval; ``Timed.ns`` is their median. A time belongs to the machine that measured it, so none is
recorded in ``mathkernels.toml``.
"""

import dataclasses
import functools
import os
import pathlib
import re
import statistics
import subprocess
import tempfile

from alloy.isa.mathcheck import built, filled
from alloy.isa.mathkernels import Kernel, Renderer, kernel, ladder, libraries, render, target_of
from alloy.isa.validate import HEADERS, c_compiler, c_flags, host_can_run

__all__ = ["REPS", "Timed", "sleef_prefix", "time_function", "time_kernel", "time_library", "time_sleef"]

ELEMENTS = 4096
#: Timed repetitions per point, each 1024 passes over the array: enough for a 95% interval on the median.
REPS = 21
RUN_TIMEOUT = 120  # seconds
LINE = re.compile(r"NS=(\S+)")

DRIVER = """
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
typedef @C@ lane;
void alloy_bench(const lane *xs, const lane *x2, lane *ys, int n);
#define N @ELEMENTS@
#define PASSES 1024  /* a rep lasts milliseconds, well above a scheduler tick's jitter */
static lane xs[N], x2[N], ys[N];
static uint64_t state = 0x9e3779b97f4a7c15ULL;
static double uniform(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (state >> 11) * 0x1p-53;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
int main(void) {
    for (int i = 0; i < N; i++) {
        xs[i] = (lane)(@LO@ + (@HI@ - @LO@) * uniform());
        x2[i] = (lane)(@YLO@ + (@YHI@ - @YLO@) * uniform());
    }
    for (int pass = 0; pass < PASSES; pass++) alloy_bench(xs, x2, ys, N);  /* the clock and the caches settle */
    printf("NS=");
    for (int rep = 0; rep < @REPS@; rep++) {
        for (int i = 0; i < N; i++) ys[i] = 0;  /* the sum stays finite: no rep pays for an overflow */
        double start = now();
        for (int pass = 0; pass < PASSES; pass++) alloy_bench(xs, x2, ys, N);
        printf("%s%.4f", rep ? "," : "", (now() - start) / ((double)PASSES * N) * 1e9);
    }
    printf(" SINK=%g\\n", (double)ys[7]);
    return 0;
}
"""

INLINED = """
#include <math.h>
#include <@HEADER@>
typedef @C@ lane;
@KERNEL@
void alloy_bench(const lane *xs, const lane *x2, lane *ys, int n) {
    (void)x2;
    for (int i = 0; i + (int)@LANES@ <= n; i += (int)@LANES@)
        @STEP@;
}
"""

#: SLEEF's vector call in the same loop as :data:`INLINED`: one call per vector of elements.
SLEEF = """
#include <@HEADER@>
#include <sleef.h>
typedef @C@ lane;
void alloy_bench(const lane *xs, const lane *x2, lane *ys, int n) {
    (void)x2;
    for (int i = 0; i + (int)@LANES@ <= n; i += (int)@LANES@)
        @STEP@;
}
"""

LIBRARY = """
#define _GNU_SOURCE
#include <math.h>
typedef @C@ lane;
void alloy_bench(const lane *restrict xs, const lane *restrict x2, lane *restrict ys, int n) {
    (void)x2;
    for (int i = 0; i < n; i++) ys[i] += @CALL@;
}
"""

#: What makes each compiler turn the loop's call into its vector library's.
VECTOR_CALLS = {"gcc": ("-O3", "-ffast-math"), "clang": ("-O3", "-ffast-math", "-fveclib=libmvec")}


@dataclasses.dataclass(slots=True, frozen=True)
class Timed:
    """One way to compute a function and what an element costs with it here: ``ns`` is the median of ``samples``, one
    per timed repetition. ``error_ulp`` is None for a library."""

    name: str
    ns: float
    error_ulp: float | None = None
    intrinsics: int | None = None
    samples: tuple[float, ...] = ()


def timed(
    name: str, samples: tuple[float, ...], error_ulp: float | None = None, intrinsics: int | None = None
) -> Timed:
    return Timed(name, statistics.median(samples), error_ulp, intrinsics, samples)


def bounds(k: Kernel) -> dict[str, str]:
    """The driver's input ranges: the kernel's first grid, which every level of a function shares."""
    grid = k.grids[0]
    return {"LO": repr(grid.lo), "HI": repr(grid.hi), "YLO": repr(grid.ylo), "YHI": repr(grid.yhi)}


def run(
    unit: str, unit_flags: list[str], k: Kernel, isa: str, link: tuple[str, ...] = ()
) -> tuple[tuple[float, ...], str]:
    """Nanoseconds per element of ``unit``'s loop, one per repetition, and the symbols it leaves to the linker."""
    cc = str(c_compiler())
    with tempfile.TemporaryDirectory(prefix="alloy_time_") as tmp:
        folder = pathlib.Path(tmp)
        (folder / "k.c").write_text(unit)
        (folder / "d.c").write_text(
            filled(
                DRIVER,
                {"C": Renderer(isa, k.dtype).fields["c"], "ELEMENTS": str(ELEMENTS), "REPS": str(REPS), **bounds(k)},
            )
        )
        built([cc, *unit_flags, "-c", str(folder / "k.c"), "-o", str(folder / "k.o")], k, isa)
        built([cc, "-O2", str(folder / "d.c"), str(folder / "k.o"), *link, "-lm", "-o", str(folder / "k")], k, isa)
        undefined = subprocess.run(["nm", "-u", str(folder / "k.o")], capture_output=True, text=True, check=False)
        done = subprocess.run([str(folder / "k")], capture_output=True, text=True, check=False, timeout=RUN_TIMEOUT)
    match = LINE.search(done.stdout)
    if match is None:
        raise RuntimeError(f"{k.name} on {isa} printed no time: {done.stderr[:300]}")
    return tuple(float(ns) for ns in match.group(1).split(",")), undefined.stdout


def time_kernel(k: Kernel, isa: str) -> Timed | None:
    """``k`` inlined in the loop; None when the host cannot run ``isa``."""
    target = target_of(isa)
    if not host_can_run(target, k.dtype) or c_compiler() is None:
        return None
    r = Renderer(target, k.dtype)
    spelled = render(k, target)
    arguments = ", ".join(r.call("load", f"{name} + i") for name in ("xs", "x2")[: len(k.args)])
    step = r.call("store", "ys + i", r.call("add", r.call("load", "ys + i"), f"{k.name}({arguments})"))
    holes = {"HEADER": HEADERS[target], "C": r.fields["c"], "KERNEL": spelled.source, "LANES": r.fields["lanes"]}
    samples, _ = run(filled(INLINED, {**holes, "STEP": step}), ["-O2", *c_flags(target, k.dtype)], k, target)
    return timed(k.level, samples, k.error_ulp, spelled.intrinsics)


def time_library(k: Kernel, isa: str) -> list[Timed]:
    """The loop with ``k``'s function as a call: scalar libm, and the vector library when the compiler takes it."""
    target = target_of(isa)
    cc = c_compiler()
    if not host_can_run(target, k.dtype) or cc is None:
        return []
    suffix = "f" if k.dtype == "f32" else ""
    call = f"{k.fn}{suffix}({', '.join(('xs[i]', 'x2[i]')[: len(k.args)])})"
    unit = filled(LIBRARY, {"C": Renderer(target, k.dtype).fields["c"], "CALL": call})
    scalar, _ = run(unit, ["-O2", "-fno-tree-vectorize", *c_flags(target, k.dtype)], k, target)
    out = [timed("libm (scalar)", scalar)]
    family = "clang" if "clang" in pathlib.Path(cc).resolve().name else "gcc"
    vector, undefined = run(unit, [*VECTOR_CALLS[family], *c_flags(target, k.dtype)], k, target)
    if "_ZGV" in undefined:  # the libmvec mangling: without it the compiler left the call scalar
        out.append(timed("libmvec", vector))
    return out


def sleef_prefix() -> pathlib.Path | None:
    """The SLEEF install to time against: ``$ALLOY_SLEEF_PREFIX``, else ``/usr/local`` (the bench images' prefix);
    None when neither holds ``include/sleef.h``."""
    prefix = pathlib.Path(os.environ.get("ALLOY_SLEEF_PREFIX", "/usr/local"))
    return prefix if (prefix / "include" / "sleef.h").is_file() else None


#: The SLEEF accuracy classes timed, by the Alloy level whose bound each matches (1.0 and 3.5 ulp).
SLEEF_LEVELS = {"SLEEF u1.0": "strict", "SLEEF u3.5": "fast"}


def time_sleef(k: Kernel, isa: str) -> list[Timed]:
    """``k``'s function as SLEEF's vector call, at each accuracy class SLEEF exports for it; empty without SLEEF or
    on a host that cannot run ``isa``."""
    target = target_of(isa)
    prefix = sleef_prefix()
    cc = c_compiler()
    if prefix is None or cc is None or not host_can_run(target, k.dtype):
        return []
    r = Renderer(target, k.dtype)
    arguments = ", ".join(r.call("load", f"{name} + i") for name in ("xs", "x2")[: len(k.args)])
    holes = {"HEADER": HEADERS[target], "C": r.fields["c"], "LANES": r.fields["lanes"]}
    link = (f"-L{prefix / 'lib'}", f"-Wl,-rpath,{prefix / 'lib'}", "-lsleef")
    out: list[Timed] = []
    symbols: set[str] = set()
    for name, level in SLEEF_LEVELS.items():
        symbol = libraries(k.fn, k.dtype, target, level).get("sleef", "")
        if not symbol or symbol in symbols:
            continue
        symbols.add(symbol)
        step = r.call("store", "ys + i", r.call("add", r.call("load", "ys + i"), f"{symbol}({arguments})"))
        unit = filled(SLEEF, {**holes, "STEP": step})
        try:
            samples, _ = run(unit, ["-O2", f"-I{prefix / 'include'}", *c_flags(target, k.dtype)], k, target, link)
        except RuntimeError:
            continue  # SLEEF exports no such accuracy class for this function (sqrt and hypot have no u1.0)
        out.append(timed(name, samples))
    return out


@functools.lru_cache(maxsize=None, typed=True)
def time_function(fn: str, dtype: str, isa: str) -> tuple[Timed, ...]:
    """Every kernel of ``fn`` and the library calls, timed once per process; empty when the host cannot run ``isa``."""
    kernels = [timed for k in ladder(fn, dtype) if (timed := time_kernel(k, isa)) is not None]
    if not kernels:
        return ()
    relaxed = kernel(fn, dtype, "relaxed")
    return (*kernels, *time_library(relaxed, isa), *time_sleef(relaxed, isa))
