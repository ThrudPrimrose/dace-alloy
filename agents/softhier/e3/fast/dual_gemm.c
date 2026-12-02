// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Fast 4-cluster RedMulE + zomem reference of e3_dual_gemm (C = A B, E = A D, 64x64 f16).
// Mirrors SummaGEMM's zomem zeroing: clusters 0/1 compute C (32 rows each), clusters 2/3 compute E.
#include "flex_redmule.h"

void alloy_kernel(uint64_t in0, uint64_t in1, uint64_t in2, uint64_t out, uint32_t n) {
    (void)n;
    const uint32_t cid = flex_get_cluster_id();
    const uint32_t half = cid & 1u;
    const uint32_t rhs_idx = cid >> 1u;
    const uint64_t rhs = rhs_idx ? in2 : in1;
    const uint32_t a_off = 0x0000u, w_off = 0x1000u, y_off = 0x3000u;

    if (flex_is_dm_core()) {
        flex_dma_async_1d(local(y_off), zomem(0), 32u * 64u * sizeof(_Float16));
        flex_dma_async_1d(local(a_off), in0 + (uint64_t)half * 4096u, 4096u);
        flex_dma_async_1d(local(w_off), rhs, 8192u);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();

    if (flex_is_first_core()) {
        flex_redmule_config(32u, 64u, 64u);
        flex_redmule_trigger(a_off, w_off, y_off, REDMULE_FP_16);
        flex_redmule_wait();
        asm volatile("" ::: "memory");
    }
    flex_intra_cluster_sync();

    if (flex_is_dm_core()) {
        flex_dma_async_1d(out + (uint64_t)rhs_idx * 8192u + (uint64_t)half * 4096u, local(y_off), 4096u);
        flex_dma_async_wait_all();
    }
}
