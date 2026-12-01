// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Scalar reference of e3_dual_gemm: cluster c computes rows [16c, 16c + 16) of C = A B and E = A D (out holds C, then
// E), f32 sums rounded to f16 once.
void alloy_kernel(uint64_t a, uint64_t b, uint64_t d, uint64_t out, uint32_t n) {
    const uint32_t rows = n / 4, row0 = flex_get_cluster_id() * rows;
    _Float16 *sa = (_Float16*)local(0), *sb = sa + rows * n, *sd = sb + n * n, *sc = sd + n * n, *se = sc + rows * n;
    if (flex_is_dm_core()) {
        flex_dma_async_1d(local(0), a + 2 * row0 * n, 2 * rows * n);
        flex_dma_async_1d(local(2 * rows * n), b, 2 * n * n);
        flex_dma_async_1d(local(2 * (rows * n + n * n)), d, 2 * n * n);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
    if (!flex_is_dm_core())
        for (uint32_t i = flex_get_core_id(); i < rows; i += 2)
            for (uint32_t j = 0; j < n; ++j) {
                float s = 0.0f, t = 0.0f;
                for (uint32_t p = 0; p < n; ++p) {
                    s += (float)sa[i * n + p] * (float)sb[p * n + j];
                    t += (float)sa[i * n + p] * (float)sd[p * n + j];
                }
                sc[i * n + j] = (_Float16)s;
                se[i * n + j] = (_Float16)t;
            }
    flex_intra_cluster_sync();
    if (flex_is_dm_core()) {
        flex_dma_async_1d(out + 2 * row0 * n, (uint64_t)(uintptr_t)sc, 2 * rows * n);
        flex_dma_async_1d(out + 2 * (n * n + row0 * n), (uint64_t)(uintptr_t)se, 2 * rows * n);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
}
