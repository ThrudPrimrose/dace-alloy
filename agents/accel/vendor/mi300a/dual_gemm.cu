// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// MI300A vendor baseline of e3_dual_gemm: C = A B and E = A D (out holds C, then E) as two hipBLASLt matmuls.
#include <hip/hip_fp16.h>
#include "lt.h"
extern "C" void alloy_kernel(const void* a, const void* b, const void* d, void* out, int n) {
    __half* c = static_cast<__half*>(out);
    lt_gemm(a, b, 1.0f, 0.0f, c, c, n);
    lt_gemm(a, d, 1.0f, 0.0f, c + size_t(n) * n, c + size_t(n) * n, n);
}
