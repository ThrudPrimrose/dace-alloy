// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// GPU reference of e3_dual_gemm: C = A B and E = A D (out holds C, then E), one thread per element of both.
#include "gpu.h"
__global__ void dual(const __half* a, const __half* b, const __half* d, __half* out, int n) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    float c = 0.0f, e = 0.0f;
    for (int p = 0; p < n; ++p) {
        const float x = __half2float(a[i * n + p]);
        c += x * __half2float(b[p * n + j]);
        e += x * __half2float(d[p * n + j]);
    }
    out[i * n + j] = __float2half(c);
    out[n * n + i * n + j] = __float2half(e);
}
extern "C" void alloy_kernel(const void* a, const void* b, const void* d, void* out, int n) {
    const dim3 block(16, 16), grid((n + 15) / 16, (n + 15) / 16);
    dual<<<grid, block>>>((const __half*)a, (const __half*)b, (const __half*)d, (__half*)out, n);
}
