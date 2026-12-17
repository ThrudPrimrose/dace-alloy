# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Tensix matrix product (alloy.targets.tensix.lower.matmul): 32 x 32 blocks as tiles, the FPU matmul row."""

import dace
import numpy

from alloy.targets.softhier.lower.gate.programs import gemm
from alloy.targets.tensix.lower import gate, matmul


def test_block_i_j_of_a_matrix_is_tile_i_times_column_tiles_plus_j() -> None:
    m = numpy.arange(64 * 96, dtype=numpy.float32).reshape(64, 96)

    flat = matmul.blocked(m)

    assert numpy.array_equal(flat[1024 * (1 * 3 + 2) : 1024 * (1 * 3 + 3)].reshape(32, 32), m[32:64, 64:96])
    assert numpy.array_equal(matmul.unblocked(flat, (64, 96)), m)


def test_a_64_cube_product_accumulates_two_k_tiles_with_the_matmul_row() -> None:
    sdfg = gemm.to_sdfg(simplify=True)

    prog = matmul.program(gate.task_of(sdfg, "gemm"), sdfg, matmul.matmul_node(sdfg))

    assert "matmul_init(c0, c1);" in prog.compute
    assert "for (uint32_t kt = 0; kt < 2; ++kt)" in prog.compute
    assert "constexpr uint32_t KT = 2, NT = 2;" in prog.reader
    assert prog.descriptor["blocked"] == ["A", "B", "C"]


def test_a_product_whose_n_differs_from_k_sizes_its_output_by_m_and_n() -> None:
    """64 x 32 by 32 x 64: C is 2 x 2 tiles, each reading A's row of one tile and B's column of one tile."""

    @dace.program
    def wide(A: dace.float16[64, 32], B: dace.float16[32, 64], C: dace.float16[64, 64]) -> None:
        C[:] = A @ B

    sdfg = wide.to_sdfg(simplify=True)

    sut = matmul.program(gate.task_of(sdfg, "wide"), sdfg, matmul.matmul_node(sdfg))

    assert sut.descriptor["output_tiles"] == 4
    assert "constexpr uint32_t KT = 1, NT = 2;" in sut.reader
