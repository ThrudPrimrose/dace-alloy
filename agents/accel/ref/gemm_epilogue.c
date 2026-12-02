// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// CPU reference of e3_gemm: D = 1.5 A B + 1.2 C, rows split over the OpenMP threads, f32 sums, f16 once.
#include <stdlib.h>
void alloy_kernel(const void* a, const void* b, const void* c, void* d, int n) {
    const _Float16 *A = a, *B = b, *C = c;
    _Float16* D = d;
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        float* row = calloc(n, sizeof(float));
        for (int p = 0; p < n; ++p) {
            const float x = (float)A[i * n + p];
            for (int j = 0; j < n; ++j) row[j] += x * (float)B[p * n + j];
        }
        for (int j = 0; j < n; ++j) D[i * n + j] = (_Float16)(1.5f * row[j] + 1.2f * (float)C[i * n + j]);
        free(row);
    }
}
