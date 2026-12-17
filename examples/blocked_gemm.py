# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A 2D-blocked GEMM, ``C = A @ B`` in float16, built with DaCe and lowered to SoftHier by Alloy.

The SDFG is what a DaCe transformation emits: a map over C's blocks and, per block, a zeroed C tile (``TileGather``
of 0), a sequential K loop that copies one A and one B panel into tiles (``CopyLibraryNode``) and accumulates their
product (``TileMMA``), then a copy of the C tile back. Each block moves data between HBM and its own cluster only, so
the clusters never talk over the NoC. :func:`alloy.tilelower.lower` does the rest: places the arrays (HBM, TCDM),
picks each node's SoftHier implementation (iDMA, RedMulE, Spatz), inserts the waits and barriers, and emits C++.

    python examples/blocked_gemm.py                  # print the generated SoftHier C++ unit
    python examples/blocked_gemm.py out/gemm         # also write a GVSoC program folder
    out/gemm/build_run.sh                            # build and simulate (SoftHier SDK and GVSoC)
    python examples/blocked_gemm.py out/gemm check   # compare the simulated C with A @ B
"""

import pathlib
import sys

import dace
import numpy
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.tileops import TileGather, TileMMA
from dace.libraries.tileops.kinds import SYMBOL
from dace.memlet import Memlet
from dace.sdfg.propagation import propagate_memlets_sdfg

from alloy import tilelower
from alloy.targets.softhier.lower import program


def blocked_gemm(m: int, n: int, k: int, tm: int, tn: int, tk: int) -> dace.SDFG:
    """``C (m x n) = A (m x k) @ B (k x n)`` in ``tm x tn`` blocks of C and ``tk``-deep panels of K."""
    sdfg = dace.SDFG("blocked_gemm")
    for name, shape in (("A", (m, k)), ("B", (k, n)), ("C", (m, n))):
        sdfg.add_array(name, shape, dace.float16)
    for name, shape in (("a", (tm, tk)), ("b", (tk, tn)), ("c", (tm, tn))):
        sdfg.add_array(name, shape, dace.float16, transient=True)
    tile = {"a": f"a[0:{tm}, 0:{tk}]", "b": f"b[0:{tk}, 0:{tn}]", "c": f"c[0:{tm}, 0:{tn}]"}
    rows, cols, depth = f"i*{tm}:(i+1)*{tm}", f"j*{tn}:(j+1)*{tn}", f"p*{tk}:(p+1)*{tk}"

    state = sdfg.add_state()
    blocks, blocks_exit = state.add_map("blocks", {"i": f"0:{m // tm}", "j": f"0:{n // tn}"})
    panels, panels_exit = state.add_map("panels", {"p": f"0:{k // tk}"}, schedule=dace.ScheduleType.Sequential)
    zero = TileGather("zero_c", (tm, tn), src_kind=SYMBOL, src_expr="0")
    load_a, load_b, store_c = CopyLibraryNode("load_a"), CopyLibraryNode("load_b"), CopyLibraryNode("store_c")
    mma = TileMMA("mma", (tm, tk, tn), beta=1)
    a, b, c_zero, c_sum = (state.add_access(name) for name in ("a", "b", "c", "c"))

    state.add_nedge(blocks, zero, Memlet())
    state.add_edge(zero, "_dst", c_zero, None, Memlet(tile["c"]))
    state.add_memlet_path(state.add_read("A"), blocks, panels, load_a, dst_conn="_cpy_in",
                          memlet=Memlet(f"A[{rows}, {depth}]"), propagate=False)  # fmt: skip
    state.add_memlet_path(state.add_read("B"), blocks, panels, load_b, dst_conn="_cpy_in",
                          memlet=Memlet(f"B[{depth}, {cols}]"), propagate=False)  # fmt: skip
    state.add_edge(load_a, "_cpy_out", a, None, Memlet(tile["a"]))
    state.add_edge(load_b, "_cpy_out", b, None, Memlet(tile["b"]))
    state.add_edge(a, None, mma, "_a", Memlet(tile["a"]))
    state.add_edge(b, None, mma, "_b", Memlet(tile["b"]))
    state.add_memlet_path(c_zero, panels, mma, dst_conn="_cin", memlet=Memlet(tile["c"]), propagate=False)
    state.add_memlet_path(mma, panels_exit, c_sum, src_conn="_c", memlet=Memlet(tile["c"]), propagate=False)
    state.add_edge(c_sum, None, store_c, "_cpy_in", Memlet(tile["c"]))
    state.add_memlet_path(store_c, blocks_exit, state.add_write("C"), src_conn="_cpy_out",
                          memlet=Memlet(f"C[{rows}, {cols}]"), propagate=False)  # fmt: skip
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return sdfg


SHAPE = {"m": 256, "n": 256, "k": 256, "tm": 64, "tn": 64, "tk": 64}


def inputs() -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(0)
    return {name: rng.uniform(-1, 1, (256, 256)).astype(numpy.float16) for name in ("A", "B")}


def check(folder: pathlib.Path) -> None:
    """Compare the C that GVSoC computed in ``folder`` with ``A @ B``."""
    arrays, cycles = program.read_results(folder)
    given = inputs()
    reference = given["A"].astype(numpy.float32) @ given["B"].astype(numpy.float32)
    numpy.testing.assert_allclose(arrays["C"].astype(numpy.float32), reference, rtol=2e-2, atol=2e-1)
    print(f"C matches A @ B; {cycles} cycles")


def main(folder: pathlib.Path | None) -> None:
    sdfg = blocked_gemm(**SHAPE)
    kernels = tilelower.lower(sdfg, "softhier")
    print(kernels)
    if folder is not None:
        program.write_folder(folder, sdfg, kernels, inputs())


if __name__ == "__main__":
    if sys.argv[2:] == ["check"]:
        check(pathlib.Path(sys.argv[1]))
    else:
        main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None)
