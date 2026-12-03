// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// cuBLASLt for the GH200 vendor baselines: row-major n x n f16 matrices, f32 compute, the heuristic's best algorithm.
// Row-major X is column-major X^T, so row-major D = alpha A B + beta C is the column-major call with A and B swapped.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void lt_must(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ALLOY_ERROR cuBLASLt %s\n", what);
        std::exit(3);
    }
}

struct Lt {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t layout{};
    cublasLtMatmulAlgo_t algo{};
    void* workspace = nullptr;
    size_t bytes = size_t{64} << 20;
    int n = 0;
};

// Set up once per n (the driver's untimed warm-up call does it).
static Lt& lt(int n) {
    static Lt s;
    if (s.n == n) return s;
    lt_must(cublasLtCreate(&s.handle) == CUBLAS_STATUS_SUCCESS, "create");
    lt_must(cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc");
    lt_must(cublasLtMatrixLayoutCreate(&s.layout, CUDA_R_16F, n, n, n) == CUBLAS_STATUS_SUCCESS, "layout");
    lt_must(cudaMalloc(&s.workspace, s.bytes) == cudaSuccess, "workspace");
    cublasLtMatmulPreference_t pref;
    lt_must(cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS, "preference");
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &s.bytes, sizeof(s.bytes));
    cublasLtMatmulHeuristicResult_t best;
    int found = 0;
    cublasLtMatmulAlgoGetHeuristic(s.handle, s.op, s.layout, s.layout, s.layout, s.layout, pref, 1, &best, &found);
    lt_must(found == 1, "no algorithm");
    s.algo = best.algo;
    s.n = n;
    return s;
}

// Row-major d = alpha a b + beta c (c may be d when beta is 0).
static void lt_gemm(const void* a, const void* b, float alpha, float beta, const void* c, void* d, int n) {
    Lt& s = lt(n);
    lt_must(cublasLtMatmul(s.handle, s.op, &alpha, b, s.layout, a, s.layout, &beta, c, s.layout, d, s.layout, &s.algo,
                           s.workspace, s.bytes, 0) == CUBLAS_STATUS_SUCCESS,
            "matmul");
}
