// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Fast 4-cluster 2-pass RedMulE + 2-core f32 softmax reference of e3_attention (128x64 f16).
// Cluster c owns 32 query rows: RedMulE computes S = Q K^T (32x64x128), cores 0-1 compute f32 softmax
// into f16 P (32x128), then RedMulE computes O = P V (32x128x64).
#include "flex_redmule.h"

static inline float fast_ref_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const int k = (int)(x * 1.4426950f + (x >= 0.0f ? 0.5f : -0.5f));
    const float r = (x - (float)k * 0.69314575f) - (float)k * 1.4286068e-6f;
    const float e = 1.0f + r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f
                    + r * (8.3333333e-3f + r * (1.3888889e-3f + r * 1.9841270e-4f))))));
    union { float f; uint32_t u; } v = {e};
    v.u += (uint32_t)k << 23;
    return v.f;
}

void alloy_kernel(uint64_t q_hbm, uint64_t k_hbm, uint64_t v_hbm, uint64_t o_hbm, uint32_t n) {
    (void)n;
    const uint32_t cid = flex_get_cluster_id();
    const uint32_t row0 = cid * 32u;
    const uint32_t q_off = 0x0000u;   // 32x64 f16 = 4 KiB
    const uint32_t k_off = 0x1000u;   // 128x64 f16 = 16 KiB
    const uint32_t kt_off = 0x5000u;  // 64x128 f16 = 16 KiB
    const uint32_t v_off = 0x9000u;   // 128x64 f16 = 16 KiB
    const uint32_t s_off = 0xD000u;   // 32x128 f16 = 8 KiB
    const uint32_t o_off = 0xF000u;   // 32x64 f16 = 4 KiB
    const uint32_t buf_off = 0x10000u; // 2 * 128 f32 = 1 KiB scratch per compute core

    if (flex_is_dm_core()) {
        flex_dma_async_1d(local(q_off), q_hbm + (uint64_t)row0 * 128u, 4096u);
        flex_dma_async_1d(local(k_off), k_hbm, 16384u);
        flex_dma_async_1d(local(v_off), v_hbm, 16384u);
        flex_dma_async_1d(local(s_off), zomem(0), 8192u);
        flex_dma_async_1d(local(o_off), zomem(0), 4096u);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();

    if (!flex_is_dm_core()) {
        const _Float16* k = (const _Float16*)local(k_off);
        _Float16* kt = (_Float16*)local(kt_off);
        for (uint32_t j = flex_get_core_id(); j < 128u; j += 2u) {
            for (uint32_t d = 0; d < 64u; ++d) kt[d * 128u + j] = k[j * 64u + d];
        }
    }
    flex_intra_cluster_sync();

    if (flex_is_first_core()) {
        flex_redmule_config(32u, 64u, 128u);
        flex_redmule_trigger(q_off, kt_off, s_off, REDMULE_FP_16);
        flex_redmule_wait();
        asm volatile("" ::: "memory");
    }
    flex_intra_cluster_sync();

    if (!flex_is_dm_core()) {
        _Float16* s_mat = (_Float16*)local(s_off);
        float* tmp = (float*)local(buf_off) + flex_get_core_id() * 128u;
        for (uint32_t i = flex_get_core_id(); i < 32u; i += 2u) {
            _Float16* row = s_mat + i * 128u;
            float top = -3.0e38f;
            for (uint32_t j = 0; j < 128u; ++j) {
                const float val = 0.125f * (float)row[j];
                tmp[j] = val;
                if (val > top) top = val;
            }
            float total = 0.0f;
            for (uint32_t j = 0; j < 128u; ++j) {
                const float w = fast_ref_expf(tmp[j] - top);
                tmp[j] = w;
                total += w;
            }
            const float inv = 1.0f / total;
            for (uint32_t j = 0; j < 128u; ++j) row[j] = (_Float16)(tmp[j] * inv);
        }
    }
    flex_intra_cluster_sync();

    if (flex_is_first_core()) {
        flex_redmule_config(32u, 128u, 64u);
        flex_redmule_trigger(s_off, v_off, o_off, REDMULE_FP_16);
        flex_redmule_wait();
        asm volatile("" ::: "memory");
    }
    flex_intra_cluster_sync();

    if (flex_is_dm_core()) {
        flex_dma_async_1d(o_hbm + (uint64_t)row0 * 128u, local(o_off), 4096u);
        flex_dma_async_wait_all();
    }
}
