// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// CPU reference of e3_graupel: cells over the OpenMP threads; in0 holds the 9 state arrays of n cells, out the 36
// rates.
#include <math.h>
#include "graupel_cell.h"
void alloy_kernel(const void* state, const void* unused1, const void* unused2, void* out, int n) {
    const float* in = state;
    float* rates = out;
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        float x[9], r[36];
        for (int k = 0; k < 9; ++k) x[k] = in[(long)k * n + i];
        graupel_cell(x, r);
        for (int k = 0; k < 36; ++k) rates[(long)k * n + i] = r[k];
    }
}
