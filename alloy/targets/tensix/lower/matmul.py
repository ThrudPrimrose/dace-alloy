# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A matrix product (DaCe's ``MatMul``) as a Tensix program: the FPU's matmul row of ``tensix.toml``
(``python -m alloy.isa lookup tensix mma bf16``), the compute kernel of its checked harness
(:func:`alloy.targets.tensix.harness.matmul_compute`) with a loop over output tiles.

The arrays are 32 x 32 blocks of the matrices, block (i, j) of an M x N matrix at tile i * N/32 + j: the gate saves
each matrix in that order (:func:`blocked`), so the host's tile, 1024 consecutive elements, is one block. Output tile
t = (t / NT, t % NT) accumulates, in DST, A's row of KT tiles times B's column of KT tiles; the host gives each core a
range of output tiles.

shortcut: the host sizes the output and the core split like the first input, so N must equal K; give the host the
output's own shape when a rectangular product is needed.
"""

from typing import Any

import dace
import numpy
from dace.libraries.blas import Gemm, MatMul

from alloy.targets.tensix import isa as tensix
from alloy.targets.tensix.harness import OUT_CB, compute_headers, dataflow_include
from alloy.targets.tensix.lower.backend import Refused
from alloy.targets.tensix.lower.split import Program

TILE = 32
Json = dict[str, Any]


def matmul_node(sdfg: dace.SDFG) -> MatMul | Gemm | None:
    """The program's matrix product, when its only computation is one."""
    found = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (MatMul, Gemm))]
    return found[0] if len(found) == 1 else None


def blocked(matrix: numpy.ndarray) -> numpy.ndarray:
    """``matrix`` as its 32 x 32 blocks in row-major block order, each block row-major: one tile per 1024 elements."""
    rows, cols = matrix.shape
    return matrix.reshape(rows // TILE, TILE, cols // TILE, TILE).transpose(0, 2, 1, 3).reshape(-1)


def unblocked(flat: numpy.ndarray, shape: tuple[int, int]) -> numpy.ndarray:
    rows, cols = shape
    return flat.reshape(rows // TILE, cols // TILE, TILE, TILE).transpose(0, 2, 1, 3).reshape(rows, cols)


def reader(kt: int, nt: int, new: bool) -> str:
    return f"""// reader: for C tiles start .. start + n - 1, A's row of {kt} tiles into CB 0 and B's column into CB 1
#include <stdint.h>
#include "{dataflow_include(new)}"

constexpr uint32_t KT = {kt}, NT = {nt};

void kernel_main() {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t start = get_arg_val<uint32_t>(1);
    constexpr auto args0 = TensorAccessorArgs<0>();
    constexpr auto args1 = TensorAccessorArgs<args0.next_compile_time_args_offset()>();
    const uint32_t bytes0 = get_tile_size(0), bytes1 = get_tile_size(1);
    const auto s0 = TensorAccessor(args0, get_arg_val<uint32_t>(2), bytes0);
    const auto s1 = TensorAccessor(args1, get_arg_val<uint32_t>(3), bytes1);
    for (uint32_t t = start; t < start + num_tiles; ++t) {{
        for (uint32_t k = 0; k < KT; ++k) {{
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            noc_async_read_tile(t / NT * KT + k, s0, get_write_ptr(0));
            noc_async_read_tile(k * NT + t % NT, s1, get_write_ptr(1));
            noc_async_read_barrier();
            cb_push_back(0, 1);
            cb_push_back(1, 1);
        }}
    }}
}}
"""


def compute(row: tensix.Row, kt: int, new: bool) -> str:
    fields = {"kind": row.kind, "header": row.header, "op": row.op}
    includes = "\n".join(f'#include "{h}"' for h in compute_headers(fields, new))
    entry = "void kernel_main()" if new else "namespace NAMESPACE {\nvoid MAIN"
    close = "" if new else "}  // namespace NAMESPACE"
    return f"""// compute: each C tile accumulates {kt} matmul_tiles in DST (the matmul row of tensix.toml)
#include <cstdint>
{includes}
{entry} {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr auto c0 = tt::CBIndex::c_0;
    constexpr auto c1 = tt::CBIndex::c_1;
    constexpr auto c16 = tt::CBIndex::c_{OUT_CB};
    {tensix.spelled(row.init, "v08" if new else "v06")};
    for (uint32_t t = 0; t < num_tiles; ++t) {{
        cb_reserve_back(c16, 1);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < {kt}; ++kt) {{
            cb_wait_front(c0, 1);
            cb_wait_front(c1, 1);
            {tensix.spelled(row.call, "v08" if new else "v06")};
            cb_pop_front(c0, 1);
            cb_pop_front(c1, 1);
        }}
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c16);
        tile_regs_release();
        cb_push_back(c16, 1);
    }}
}}
{close}
"""


def writer(new: bool) -> str:
    return f"""// writer: C tiles start .. start + n - 1 from CB {OUT_CB}
#include <stdint.h>
#include "{dataflow_include(new)}"

void kernel_main() {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t start = get_arg_val<uint32_t>(1);
    constexpr auto args = TensorAccessorArgs<0>();
    const uint32_t bytes = get_tile_size({OUT_CB});
    const auto s = TensorAccessor(args, get_arg_val<uint32_t>(2), bytes);
    for (uint32_t t = start; t < start + num_tiles; ++t) {{
        cb_wait_front({OUT_CB}, 1);
        noc_async_write_tile(t, s, get_read_ptr({OUT_CB}));
        noc_async_write_barrier();
        cb_pop_front({OUT_CB}, 1);
    }}
}}
"""


def program(task: Json, sdfg: dace.SDFG, node: MatMul | Gemm, version: str = "v08") -> Program:
    """The Tensix program of ``C = A @ B``: whole 32 x 32 tiles, N = K (see the module's shortcut)."""
    if isinstance(node, Gemm) and (node.alpha != 1 or node.beta != 0 or node.transA or node.transB):
        raise Refused(f"{node.label}: Tensix computes C = A @ B (alpha 1, beta 0, no transposes)")
    a, b = (str(entry[0]) for entry in task["inputs"])  # [name, low, high]
    (m, k), n = (int(s) for s in sdfg.arrays[a].shape), int(sdfg.arrays[b].shape[1])
    if m % TILE or k % TILE or n % TILE:
        raise Refused(f"{node.label}: {m} x {k} by {k} x {n}; a Tensix matmul takes whole 32 x 32 tiles")
    if n != k:
        raise Refused(f"{node.label}: N {n} != K {k}; the host sizes the output like A")
    (row,) = [r for r in tensix.rows() if r.op == "mma" and r.unit == "FPU"]
    new = version == "v08"
    interleaved = {"kind": "interleaved", "cores": 0, "tiles": 0, "map": None}
    descriptor: Json = {
        **task,
        "reduce": "",
        "options": {"cores": 0},
        "placement": dict.fromkeys((a, b, str(task["output"])), interleaved),
        "blocked": [a, b, str(task["output"])],
        "rows": {"mma": f"row mma FPU (matmul), {tensix.spelled(row.call, version)}"},
    }
    config: dict[str, object] = {
        "fp32_dest_acc_en": True,
        "math_approx_mode": False,
        "math_fidelity": "HiFi4",  # tensix.toml's mma: HiFi4 keeps every mantissa bit of the TF32 products
        "unpack_to_dest_fp32": [],
        "extra_cbs": [],
    }
    return Program(
        task["name"], reader(k // TILE, n // TILE, new), compute(row, k // TILE, new), writer(new), config, descriptor
    )
