# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tile nodes of :mod:`blocked_gemm` (a ``CopyLibraryNode`` load and a ``TileMMA``) asked on GPU targets.

Each node becomes an :class:`alloy.isa.ask.Request` built from its memlets: the operand's array gives the element
type, the memlet subset the tile shape, and :data:`PLACE` the memory space, layout and swizzle the target reads.
:func:`alloy.isa.ask.ask_all` answers both nodes as one kernel: ``sm90`` with a TMA copy into 128B-swizzled shared
memory and ``wgmma``, ``gfx942`` and ``gfx90a`` with an XOR-swizzled LDS copy and MFMA.

    python examples/tile_isa.py            # sm90, gfx942, gfx90a; prints each answer's unit and steps
    python examples/tile_isa.py sm90       # one target, with the code to paste
"""

import sys

import dace
from blocked_gemm import SHAPE, blocked_gemm
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.tileops import TileMMA
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge

from alloy.isa.ask import Combined, Operand, Request, ask_all

#: Per target: the swizzle of a shared tile, as the target's TMA or LDS copy writes it.
SWIZZLE = {"sm90": "b128", "gfx942": "xor:8", "gfx90a": "xor:8"}
#: Per array of the SDFG: the memory space it lives in on a GPU. The accumulator tile ``c`` stays in registers.
PLACE = {"A": "global", "B": "global", "a": "shared", "b": "shared", "c": "register"}
#: The accumulator type: the f16 tile kernels accumulate in f32 and round once at the store.
ACCUMULATOR = "f32"


def operand(sdfg: dace.SDFG, edge: MultiConnectorEdge[Memlet], target: str) -> Operand:
    """The operand ``edge``'s memlet names on ``target``."""
    name = edge.data.data
    space = PLACE[name]
    dtype = ACCUMULATOR if space == "register" else sdfg.arrays[name].dtype.to_string().replace("float", "f")
    shape = tuple(int(n) for n in edge.data.subset.size())
    swizzle = SWIZZLE[target] if space == "shared" else "none"
    return Operand(space, dtype, shape, "row_major", swizzle)  # type: ignore[arg-type]


def requests(sdfg: dace.SDFG, target: str) -> list[Request]:
    """One request per tile node of ``sdfg`` on the K loop's path: ``load_a`` as a copy, ``mma`` as an mma."""
    state = sdfg.start_state
    found: dict[str, nodes.LibraryNode] = {n.label: n for n in state.nodes() if isinstance(n, nodes.LibraryNode)}
    load, mma = found["load_a"], found["mma"]
    assert isinstance(load, CopyLibraryNode) and isinstance(mma, TileMMA)
    copy_ops = {"src": operand(sdfg, state.in_edges(load)[0], target),
                "dst": operand(sdfg, state.out_edges(load)[0], target)}  # fmt: skip
    mma_ops = {e.dst_conn.lstrip("_"): operand(sdfg, e, target) for e in state.in_edges(mma) if e.dst_conn != "_cin"}
    mma_ops["c"] = operand(sdfg, state.out_edges(mma)[0], target)
    return [Request(target, "copy", copy_ops), Request(target, "mma", mma_ops)]


def main(targets: list[str]) -> None:
    sdfg = blocked_gemm(**SHAPE)
    for target in targets:
        answer = ask_all(requests(sdfg, target), verify=False)
        if not isinstance(answer, Combined):
            raise SystemExit(f"{target}: {answer}")
        print(f"== {target}: {', '.join(answer.feeds)}")
        for found in answer.answers:
            print(f"{found.request.op} on {found.unit}:")
            print("\n".join(f"  {step.spelling}" for step in found.steps))
            if len(targets) == 1:
                print(found.code)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SWIZZLE))
