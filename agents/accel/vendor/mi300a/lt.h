// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// hipBLASLt for the MI300A vendor baselines: row-major n x n f16 matrices, f32 compute, the heuristic's best algorithm.
// Row-major X is column-major X^T, so row-major D = alpha A B + beta C is the column-major call with A and B swapped.
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

static void lt_must(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ALLOY_ERROR hipBLASLt %s\n", what);
        std::exit(3);
    }
}

struct Lt {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t layout{};
    hipblasLtMatmulAlgo_t algo{};
    void* workspace = nullptr;
    size_t bytes = size_t{64} << 20;
    int n = 0;
};

// Set up once per n (the driver's untimed warm-up call does it).
static Lt& lt(int n) {
    static Lt s;
    if (s.n == n) return s;
    lt_must(hipblasLtCreate(&s.handle) == HIPBLAS_STATUS_SUCCESS, "create");
    lt_must(hipblasLtMatmulDescCreate(&s.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS, "desc");
    lt_must(hipblasLtMatrixLayoutCreate(&s.layout, HIP_R_16F, n, n, n) == HIPBLAS_STATUS_SUCCESS, "layout");
    lt_must(hipMalloc(&s.workspace, s.bytes) == hipSuccess, "workspace");
    hipblasLtMatmulPreference_t pref;
    lt_must(hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS, "preference");
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &s.bytes, sizeof(s.bytes));
    hipblasLtMatmulHeuristicResult_t best;
    int found = 0;
    hipblasLtMatmulAlgoGetHeuristic(s.handle, s.op, s.layout, s.layout, s.layout, s.layout, pref, 1, &best, &found);
    lt_must(found == 1, "no algorithm");
    s.algo = best.algo;
    s.n = n;
    return s;
}

// Row-major d = alpha a b + beta c (c may be d when beta is 0).
static void lt_gemm(const void* a, const void* b, float alpha, float beta, const void* c, void* d, int n) {
    Lt& s = lt(n);
    lt_must(hipblasLtMatmul(s.handle, s.op, &alpha, b, s.layout, a, s.layout, &beta, c, s.layout, d, s.layout, &s.algo,
                           s.workspace, s.bytes, 0) == HIPBLAS_STATUS_SUCCESS,
            "matmul");
}
