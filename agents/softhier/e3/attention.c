// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Scalar reference of e3_attention: cluster c computes query rows [32c, 32c + 32) of softmax(Q K^T / 8) V (n = 128
// keys, head 64), scores and sums in f32, the output rounded to f16 once.
#define ALLOY_D 64
void alloy_kernel(uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint32_t n) {
    const uint32_t rows = n / 4, row0 = flex_get_cluster_id() * rows;
    _Float16 *sq = (_Float16*)local(0), *sk = sq + rows * ALLOY_D, *sv = sk + n * ALLOY_D, *so = sv + n * ALLOY_D;
    float* score = (float*)(so + rows * ALLOY_D) + flex_get_core_id() * n;  // one row of scores per compute core
    if (flex_is_dm_core()) {
        flex_dma_async_1d(local(0), q + 2 * row0 * ALLOY_D, 2 * rows * ALLOY_D);
        flex_dma_async_1d((uint64_t)(uintptr_t)sk, k, 2 * n * ALLOY_D);
        flex_dma_async_1d((uint64_t)(uintptr_t)sv, v, 2 * n * ALLOY_D);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
    if (!flex_is_dm_core())
        for (uint32_t i = flex_get_core_id(); i < rows; i += 2) {
            float top = -3.0e38f, total = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                float s = 0.0f;
                for (uint32_t p = 0; p < ALLOY_D; ++p) s += (float)sq[i * ALLOY_D + p] * (float)sk[j * ALLOY_D + p];
                score[j] = 0.125f * s;
                top = score[j] > top ? score[j] : top;
            }
            for (uint32_t j = 0; j < n; ++j) {
                score[j] = alloy_ref_expf(score[j] - top);
                total += score[j];
            }
            for (uint32_t p = 0; p < ALLOY_D; ++p) {
                float s = 0.0f;
                for (uint32_t j = 0; j < n; ++j) s += score[j] * (float)sv[j * ALLOY_D + p];
                so[i * ALLOY_D + p] = (_Float16)(s / total);
            }
        }
    flex_intra_cluster_sync();
    if (flex_is_dm_core()) {
        flex_dma_async_1d(o + 2 * row0 * ALLOY_D, (uint64_t)(uintptr_t)so, 2 * rows * ALLOY_D);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
}
