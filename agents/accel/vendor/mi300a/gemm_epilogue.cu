// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// MI300A vendor baseline of e3_gemm: D = 1.5 A B + 1.2 C as one hipBLASLt matmul with C and D apart.
#include "lt.h"
extern "C" void alloy_kernel(const void* a, const void* b, const void* c, void* d, int n) {
    lt_gemm(a, b, 1.5f, 1.2f, c, d, n);
}
