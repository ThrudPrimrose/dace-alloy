# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``TileMMA`` on RedMulE: ``c (M x N) += a (M x K) b (K x N)``, float16, packed row-major in TCDM.

The compute core configures and triggers RedMulE. The ``RedmuleWait`` node after it completes the product. ``beta = 0``
zeroes ``c`` with Spatz first, on the same core.
"""

import dace
from dace import dtypes
from dace.libraries.tileops import TileMMA
from dace.sdfg import nodes

from alloy.targets.softhier.lower.library.common import (
    COMPUTE_CORE,
    LoweringError,
    edge_desc,
    guarded_tasklet,
    in_edges,
    out_edges,
    pointer_to,
    register,
    tcdm_tile_reason,
)

IMPLEMENTATION = "SoftHierRedMulE"


def mma(node: TileMMA, state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
    """The RedMulE call, after a Spatz fill of ``c`` for ``beta = 0``."""
    node.validate(sdfg, state)
    if node.alpha != 1 or node.beta not in (0, 1):
        raise LoweringError(f"{node.label}: RedMulE computes c = a @ b (+ c), alpha 1 and beta 0 or 1")
    ins, out = in_edges(state, node), out_edges(state, node)["_c"]
    # validate() already requires one dtype for _a, _b and _c; _cin shares _c's container
    if edge_desc(sdfg, out).dtype != dtypes.float16:
        raise LoweringError(f"{node.label}: RedMulE takes float16 operands")
    if "_cin" in ins and (ins["_cin"].data.data, ins["_cin"].data.subset) != (out.data.data, out.data.subset):
        raise LoweringError(f"{node.label}: RedMulE accumulates in place; _cin and _c must be the same container")
    operands = {conn: edge for conn, edge in ins.items() if conn in ("_a", "_b", "_cin")}
    for conn, edge in (*operands.items(), ("_c", out)):
        reason = tcdm_tile_reason(sdfg, edge, f"{node.label}: {conn}")
        if reason is not None:
            raise LoweringError(reason)
    m, k, n = node.widths
    # RedMulE reads c through its own TCDM port: the fill's vector stores must have landed
    zero = f"dsh_rvv_fill_f16(_c, (dsh_f16)0, {m * n});\ndsh_vfence();\n" if node.beta == 0 else ""
    return guarded_tasklet(
        f"{node.label}_redmule",
        {conn: pointer_to(sdfg, edge) for conn, edge in operands.items()},
        {"_c": pointer_to(sdfg, out)},
        COMPUTE_CORE,
        f"{zero}dsh_redmule_mma(_a, _b, _c, {m}, {k}, {n});",
    )


register(TileMMA, IMPLEMENTATION, mma)
