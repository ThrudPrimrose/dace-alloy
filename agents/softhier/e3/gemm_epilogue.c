// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Scalar reference of e3_gemm: cluster c computes rows [16c, 16c + 16) of D = 1.5 A B + 1.2 C, f32 sums, f16 once.
void alloy_kernel(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint32_t n) {
    const uint32_t rows = n / 4, row0 = flex_get_cluster_id() * rows;
    _Float16 *sa = (_Float16*)local(0), *sb = sa + rows * n, *sc = sb + n * n;
    if (flex_is_dm_core()) {
        flex_dma_async_1d(local(0), a + 2 * row0 * n, 2 * rows * n);
        flex_dma_async_1d(local(2 * rows * n), b, 2 * n * n);
        flex_dma_async_1d(local(2 * (rows * n + n * n)), c + 2 * row0 * n, 2 * rows * n);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
    if (!flex_is_dm_core())
        for (uint32_t i = flex_get_core_id(); i < rows; i += 2)
            for (uint32_t j = 0; j < n; ++j) {
                float s = 0.0f;
                for (uint32_t p = 0; p < n; ++p) s += (float)sa[i * n + p] * (float)sb[p * n + j];
                sc[i * n + j] = (_Float16)(1.5f * s + 1.2f * (float)sc[i * n + j]);
            }
    flex_intra_cluster_sync();
    if (flex_is_dm_core()) {
        flex_dma_async_1d(d + 2 * row0 * n, local(2 * (rows * n + n * n)), 2 * rows * n);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
}
