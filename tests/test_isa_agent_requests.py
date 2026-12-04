# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Requests agents sent in the E3 runs (asks.log, 12-02 and 12-03) that got a usage error or no answer: each now gets
the answer it was after."""

import subprocess
import sys

import pytest


def answer(request: str) -> tuple[int, str]:
    done = subprocess.run([sys.executable, "-m", "alloy.isa", *request.split()], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        ("ask lookup tensix matmul bf16", "call: matmul_tiles(c0, c1, 0, 0, 0, false)"),
        ("ask ops", "reduce_add"),
        ("softhier mma --a shared:f16:64x64 --b shared:f16:64x64 --c shared:f16:64x64", "feasible on redmule"),
        ("reverse matmul_tiles", "uint32_t in1_tile_index, uint32_t idst, const uint32_t transpose)"),
        ("reverse mul_unary_tile_init", "initialized by: binop_with_scalar_tile_init"),
        ("assist flex_redmule_config", "the SoftHier SDK call of the mma row: lookup softhier mma"),
        ("lookup tensix copy f32", "ask tensix copy --src global:f32:32x32 --dst shared:f32:32x32"),
        ("lookup tensix mul sfpu", "sfpu is a unit, not an operation or element type"),
        ("time softhier all f16", "time measures CPU kernels on this host only"),
        ("tile softhier gemm 64 64 64", "for its matrix unit: ask softhier mma"),
        ("lookup hip mma f16", "gfx942 mma: feasible on mfma"),
        ("lookup cuda mma bf16", "sm90 mma: feasible on warpgroup"),
        ("lookup softhier exp f32", "softhier exp: feasible on spatz"),
        ("reverse vfmacc.vf", "vfmacc.vv = fma on rvv"),
        ("reverse __riscv_vfmul_vf_f32m1", "__riscv_vfmul_vv_f32m1 = mul on rvv/f32"),
        # Reproducers (12-04, HANDOFF-E3-v2 gaps): a register group other than m1, and a row's typed function name
        ("reverse __riscv_vfmacc_vv_f32m2", "__riscv_vfmacc_vv_f32m1 = fma on rvv/f32"),
        ("reverse __riscv_vfmul_vf_f32m4", "__riscv_vfmul_vv_f32m1 = mul on rvv/f32"),
        ("lookup softhier load_f16", "softhier/f16/load: load on spatz"),
        ("lookup softhier alloy_store_f32", "softhier/f32/store: store on spatz"),
        # Reproducers (12-04, v0.1.7): RVV f16 lanes (Zvfh) and the widening forms
        ("reverse __riscv_vfadd_vv_f16m1", "__riscv_vfadd_vv_f16m1 = add on rvv/f16"),
        ("reverse __riscv_vfmacc_vv_f16m2", "__riscv_vfmacc_vv_f16m1 = fma on rvv/f16"),
        ("reverse vfwmacc.vf", "__riscv_vfwmacc_vv_f32m1 on rvv: helps fma"),
        ("reverse __riscv_vfwadd_wv_f32m1", "__riscv_vfwadd_wv_f32m1 on rvv: helps add"),
        ("reverse __riscv_vfwadd_wf_f32m2", "__riscv_vfwadd_wv_f32m1 on rvv: helps add"),
        ("reverse __riscv_vfwmul_vv_f64m1", "f32 operands into f64 lanes"),
        ("ask softhier exp --x shared:f16:300", "softhier exp: feasible on spatz"),
        ("lookup softhier tanh f16", "alloy_tanh_f16"),
    ],
)
def test_a_request_an_agent_sent_gets_the_answer_it_was_after(request_: str, expected: str) -> None:
    text = answer(request_)[1]
    assert expected in text and "usage:" not in text, text
