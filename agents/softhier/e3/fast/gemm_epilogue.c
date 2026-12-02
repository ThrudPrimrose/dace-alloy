// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Fast 4-cluster RedMulE + Spatz RVV reference of e3_gemm (D = 1.5 A B + 1.2 C, 64x64 f16).
// Overlaps B transfer with Spatz pre-scaling of A (1.5x) and C (1.2x), then runs RedMulE C += A*B.
#include <riscv_vector.h>
#include "flex_redmule.h"

void alloy_kernel(uint64_t in0, uint64_t in1, uint64_t in2, uint64_t out, uint32_t n) {
    (void)n;
    const uint32_t cid = flex_get_cluster_id();
    const uint32_t tile_bytes = 16u * 64u * sizeof(_Float16);
    const uint64_t tile_off = (uint64_t)cid * tile_bytes;
    const uint32_t a_off = 0x0000u, c_off = 0x0800u, b_off = 0x1000u;

    if (flex_is_dm_core()) {
        flex_dma_async_1d(local(a_off), in0 + tile_off, tile_bytes);
        flex_dma_async_1d(local(c_off), in2 + tile_off, tile_bytes);
        flex_dma_async_wait_all();
        flex_dma_async_1d(local(b_off), in1, 64u * 64u * sizeof(_Float16));
    }
    flex_intra_cluster_sync();

    if (flex_is_first_core()) {
        _Float16* a = (_Float16*)local(a_off);
        _Float16* c = (_Float16*)local(c_off);
        const size_t vl = __riscv_vsetvl_e16m8(128u);
        for (uint32_t i = 0; i < 1024u; i += 128u) {
            vfloat16m8_t va = __riscv_vle16_v_f16m8(a + i, vl);
            vfloat16m8_t vc = __riscv_vle16_v_f16m8(c + i, vl);
            __riscv_vse16_v_f16m8(a + i, __riscv_vfmul_vf_f16m8(va, (_Float16)1.5f, vl), vl);
            __riscv_vse16_v_f16m8(c + i, __riscv_vfmul_vf_f16m8(vc, (_Float16)1.2f, vl), vl);
        }
    }
    if (flex_is_dm_core()) flex_dma_async_wait_all();
    flex_intra_cluster_sync();

    if (flex_is_first_core()) {
        flex_redmule_config(16u, 64u, 64u);
        flex_redmule_trigger(a_off, b_off, c_off, REDMULE_FP_16);
        flex_redmule_wait();
        asm volatile("" ::: "memory");
    }
    flex_intra_cluster_sync();

    if (flex_is_dm_core()) {
        flex_dma_async_1d(out + tile_off, local(c_off), tile_bytes);
        flex_dma_async_wait_all();
    }
}
