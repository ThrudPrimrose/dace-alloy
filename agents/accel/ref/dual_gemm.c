// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// CPU reference of e3_dual_gemm: C = A B and E = A D (out holds C, then E), rows over the OpenMP threads.
#include <stdlib.h>
void alloy_kernel(const void* a, const void* b, const void* d, void* out, int n) {
    const _Float16 *A = a, *B = b, *D = d;
    _Float16* O = out;
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        float* c = calloc(2 * (size_t)n, sizeof(float));
        float* e = c + n;
        for (int p = 0; p < n; ++p) {
            const float x = (float)A[i * n + p];
            for (int j = 0; j < n; ++j) {
                c[j] += x * (float)B[p * n + j];
                e[j] += x * (float)D[p * n + j];
            }
        }
        for (int j = 0; j < n; ++j) {
            O[i * n + j] = (_Float16)c[j];
            O[(size_t)n * n + i * n + j] = (_Float16)e[j];
        }
        free(c);
    }
}
