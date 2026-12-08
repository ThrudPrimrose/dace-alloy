// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Verified reference Kestrel-API GEMM kernel for AMD MI300A (e3_gemm: D = 1.5*A*B + 1.2*C).
#include "kestrel_tile.h"

__global__ __launch_bounds__(KESTREL_BLOCK_THREADS) void kestrel_gemm_ref(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    const __half* __restrict__ C,
    __half* __restrict__ D,
    int n) {
  __shared__ kestrel_tile_buf_t sA;
  __shared__ kestrel_tile_buf_t sB;
  kestrel_acc_t acc;
  kestrel_zero_acc(&acc);

  const int m0 = static_cast<int>(blockIdx.y) * KESTREL_TILE_M;
  const int n0 = static_cast<int>(blockIdx.x) * KESTREL_TILE_N;

  for (int k0 = 0; k0 < n; k0 += KESTREL_TILE_K) {
    const kestrel_handle_t hA = kestrel_stage_tile(&sA, A, m0, k0, n, KESTREL_SWZ_XOR8, 0);
    const kestrel_handle_t hB = kestrel_stage_tile(&sB, B, k0, n0, n, KESTREL_SWZ_XOR8, 1);
    (void)kestrel_sync_stage(hA);
    (void)kestrel_sync_stage(hB);
    kestrel_mma_64x64(&acc, &sA, &sB, KESTREL_SWZ_XOR8);
    __syncthreads();
  }
  kestrel_store_epilogue(&acc, C, D, m0, n0, n, 1.5f, 1.2f);
}

extern "C" void alloy_kernel(const void* in0, const void* in1, const void* in2, void* out, int n) {
  dim3 grid(static_cast<unsigned>(n / KESTREL_TILE_N), static_cast<unsigned>(n / KESTREL_TILE_M));
  dim3 block(KESTREL_BLOCK_THREADS);
  hipLaunchKernelGGL(
      kestrel_gemm_ref,
      grid,
      block,
      0,
      0,
      static_cast<const __half*>(in0),
      static_cast<const __half*>(in1),
      static_cast<const __half*>(in2),
      static_cast<__half*>(out),
      n);
}
