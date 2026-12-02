// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// GPU reference of e3_attention: O = softmax(Q K^T / 8) V per head (16 heads, n keys, head 64), one thread per query
// row with an online softmax, f32 throughout, f16 once.
#include "gpu.h"
#define ALLOY_HEADS 16
#define ALLOY_D 64
__global__ void attend(const __half* q, const __half* k, const __half* v, __half* o, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= ALLOY_HEADS * n) return;
    const long base = (long)(row / n) * n * ALLOY_D;
    const __half* qr = q + (long)row * ALLOY_D;
    float acc[ALLOY_D], top = -3.0e38f, total = 0.0f;
    for (int p = 0; p < ALLOY_D; ++p) acc[p] = 0.0f;
    for (int j = 0; j < n; ++j) {
        float s = 0.0f;
        for (int p = 0; p < ALLOY_D; ++p) s += __half2float(qr[p]) * __half2float(k[base + (long)j * ALLOY_D + p]);
        s *= 0.125f;
        const float next = s > top ? s : top, scale = expf(top - next), w = expf(s - next);
        total = total * scale + w;
        for (int p = 0; p < ALLOY_D; ++p) acc[p] = acc[p] * scale + w * __half2float(v[base + (long)j * ALLOY_D + p]);
        top = next;
    }
    for (int p = 0; p < ALLOY_D; ++p) o[(long)row * ALLOY_D + p] = __float2half(acc[p] / total);
}
extern "C" void alloy_kernel(const void* q, const void* k, const void* v, void* o, int n) {
    attend<<<(ALLOY_HEADS * n + 127) / 128, 128>>>((const __half*)q, (const __half*)k, (const __half*)v, (__half*)o, n);
}
