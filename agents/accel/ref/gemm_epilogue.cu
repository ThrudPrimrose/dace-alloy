// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// GPU reference of e3_gemm: D = 1.5 A B + 1.2 C, one thread per element of D, f32 sums, f16 once.
#include "gpu.h"
__global__ void gemm(const __half* a, const __half* b, const __half* c, __half* d, int n) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    float s = 0.0f;
    for (int p = 0; p < n; ++p) s += __half2float(a[i * n + p]) * __half2float(b[p * n + j]);
    d[i * n + j] = __float2half(1.5f * s + 1.2f * __half2float(c[i * n + j]));
}
extern "C" void alloy_kernel(const void* a, const void* b, const void* c, void* d, int n) {
    const dim3 block(16, 16), grid((n + 15) / 16, (n + 15) / 16);
    gemm<<<grid, block>>>((const __half*)a, (const __half*)b, (const __half*)c, (__half*)d, n);
}
