// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// CPU reference of e3_attention: O = softmax(Q K^T / 8) V per head (16 heads, n keys, head 64), query rows over the
// OpenMP threads, f32 throughout, f16 once.
#include <math.h>
#include <stdlib.h>
#define ALLOY_HEADS 16
#define ALLOY_D 64
void alloy_kernel(const void* q, const void* k, const void* v, void* o, int n) {
    const _Float16 *Q = q, *K = k, *V = v;
    _Float16* O = o;
#pragma omp parallel for
    for (long row = 0; row < (long)ALLOY_HEADS * n; ++row) {
        const long base = row / n * n * ALLOY_D;
        float* score = malloc(n * sizeof(float));
        float top = -3.0e38f, total = 0.0f;
        for (int j = 0; j < n; ++j) {
            float s = 0.0f;
            for (int p = 0; p < ALLOY_D; ++p) s += (float)Q[row * ALLOY_D + p] * (float)K[base + (long)j * ALLOY_D + p];
            score[j] = 0.125f * s;
            top = score[j] > top ? score[j] : top;
        }
        for (int j = 0; j < n; ++j) total += score[j] = expf(score[j] - top);
        for (int p = 0; p < ALLOY_D; ++p) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += score[j] * (float)V[base + (long)j * ALLOY_D + p];
            O[row * ALLOY_D + p] = (_Float16)(s / total);
        }
        free(score);
    }
}
