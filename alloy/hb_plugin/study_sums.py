# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The three sum kernels of the Tensix agent study, each one total over whole vectors.

The study froze its tasks on hpcagent-bench 1.2.0. Bench 1.2.1 sums every row of a matrix instead, which the study's
host contract cannot run. ``tsvc_2_s311`` and ``tsvc_2_s313`` are adapted from TSVC_2 (github.com/UoB-HPC/TSVC_2),
NCSA/MIT license (UIUC). ``transc_log_sincos_sum`` is from HPCAgent-Bench."""

import dataclasses
import math
from math import cos, log, sin

import dace
from dace.frontend.python.parser import DaceProgram

__all__ = ["SUMS", "Sum"]

LEN_1D = dace.symbol("LEN_1D", dtype=dace.int64)


@dataclasses.dataclass(slots=True, frozen=True)
class Sum:
    """One kernel, and the range the host draws each input from."""

    program: DaceProgram
    domains: dict[str, tuple[float, float]]


@dace.program
def s311(a: dace.float32[LEN_1D], sum_out: dace.float32[1]) -> None:
    sum_out[0] = 0.0
    for i in range(LEN_1D):  # pyright: ignore[reportArgumentType] -- a DaCe symbol
        sum_out[0] = sum_out[0] + a[i]


@dace.program
def s313(a: dace.float32[LEN_1D], b: dace.float32[LEN_1D], dot: dace.float32[1]) -> None:
    dot[0] = 0.0
    for i in range(LEN_1D):  # pyright: ignore[reportArgumentType] -- a DaCe symbol
        dot[0] = dot[0] + a[i] * b[i]


@dace.program
def log_sincos_sum(x: dace.float32[LEN_1D], t: dace.float32[LEN_1D], out: dace.float32[1]) -> None:
    out[0] = 0.0
    for i in range(LEN_1D):  # pyright: ignore[reportArgumentType] -- a DaCe symbol
        out[0] = out[0] + log(x[i]) * cos(t[i]) + sin(t[i])


#: The kernels by task name.
SUMS = {
    "transc_log_sincos_sum": Sum(log_sincos_sum, {"x": (1.0, 10.0), "t": (0.0, math.pi / 2)}),
    "tsvc_2_s311": Sum(s311, {"a": (0.0, 1.0)}),
    "tsvc_2_s313": Sum(s313, {"a": (0.0, 1.0), "b": (0.0, 1.0)}),
}
