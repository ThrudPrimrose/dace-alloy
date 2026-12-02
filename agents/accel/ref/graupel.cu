// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// GPU reference of e3_graupel: one thread per cell; in0 holds the 9 state arrays of n cells, out the 36 rates.
#include "gpu.h"
#include "graupel_cell.h"
__global__ void rates(const float* state, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x[9], r[36];
    for (int k = 0; k < 9; ++k) x[k] = state[(long)k * n + i];
    graupel_cell(x, r);
    for (int k = 0; k < 36; ++k) out[(long)k * n + i] = r[k];
}
extern "C" void alloy_kernel(const void* state, const void* unused1, const void* unused2, void* out, int n) {
    rates<<<(n + 255) / 256, 256>>>((const float*)state, (float*)out, n);
}
