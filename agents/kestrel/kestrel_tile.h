// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Controlled renamed-interface tile API backed by real AMD MI300A (gfx942) LDS XOR-swizzle + MFMA.
// Holds hardware, compiler (ROCm 7.2 hipcc), and workload (4096x4096 FP16 GEMM) fixed while
// replacing public HIP/MFMA spellings with an unseen zero-public-code interface.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 kestrel_f16x4 __attribute__((ext_vector_type(4)));
typedef long kestrel_i64x2 __attribute__((ext_vector_type(2)));
typedef float kestrel_f32x16 __attribute__((ext_vector_type(16)));

// Required block geometry: 4 Wave64s = 256 threads computing one 64x64 output tile.
static constexpr int KESTREL_TILE_M = 64;
static constexpr int KESTREL_TILE_N = 64;
static constexpr int KESTREL_TILE_K = 64;
static constexpr int KESTREL_BLOCK_THREADS = 256;

// Swizzle layout selector codes.
static constexpr int KESTREL_SWZ_LINEAR = 0x00;
static constexpr int KESTREL_SWZ_XOR4 = 0x3C;
static constexpr int KESTREL_SWZ_XOR8 = 0x5A;

struct alignas(16) kestrel_tile_buf_t {
  kestrel_i64x2 slots[64 * 8];
};

struct kestrel_acc_t {
  kestrel_f32x16 reg;
};

typedef int kestrel_handle_t;

__device__ __forceinline__ void kestrel_zero_acc(kestrel_acc_t* acc) {
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    acc->reg[g] = 0.0f;
  }
}

// Stage one 64x64 FP16 tile from global memory into LDS.
// transpose == 0: loads M-major 64x64 slice at (row0, col0) with row stride ld.
// transpose == 1: loads B[k0:k0+64, n0:n0+64] transposed into N-major [n_local, k_local] LDS slots.
__device__ __forceinline__ kestrel_handle_t kestrel_stage_tile(
    kestrel_tile_buf_t* dst,
    const __half* __restrict__ src,
    int row0,
    int col0,
    int ld,
    int swz_mode,
    int transpose) {
  const int tid = static_cast<int>(threadIdx.x);
  if (transpose == 0) {
    const char* base = reinterpret_cast<const char*>(src);
    const long row_bytes = static_cast<long>(ld) * 2L;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + 256 * it;
      const int r = idx / 8;
      const int c = idx % 8;
      const int slot_c = (swz_mode == KESTREL_SWZ_XOR8) ? (c ^ (r & 7)) : c;
      const long off = static_cast<long>(row0 + r) * row_bytes + static_cast<long>(col0) * 2L + 16L * c;
      dst->slots[r * 8 + slot_c] = *reinterpret_cast<const kestrel_i64x2*>(base + off);
    }
  } else {
    // Load 64x64 tile B[row0..row0+64, col0..col0+64] and store transposed as [n_local, k_local] in LDS.
    __half* dst_h = reinterpret_cast<__half*>(dst->slots);
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + 256 * it;
      const int n_loc = idx / 64;
      const int k_loc = idx % 64;
      const int chunk = k_loc / 8;
      const int elem = k_loc % 8;
      const int slot_c = (swz_mode == KESTREL_SWZ_XOR8) ? (chunk ^ (n_loc & 7)) : chunk;
      dst_h[(n_loc * 8 + slot_c) * 8 + elem] = src[static_cast<size_t>(row0 + k_loc) * ld + (col0 + n_loc)];
    }
  }
  return 1;
}

__device__ __forceinline__ int kestrel_sync_stage(kestrel_handle_t handle) {
  __syncthreads();
  return handle;
}

// Execute 8x 32x32x8 FP16->FP32 MFMA steps across 4 Wave64s (256 threads).
// Both sA and sB must have been staged with KESTREL_SWZ_XOR8.
__device__ __forceinline__ void kestrel_mma_64x64(
    kestrel_acc_t* acc,
    const kestrel_tile_buf_t* sA,
    const kestrel_tile_buf_t* sB,
    int swz_mode) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / 64;
  const int lane = tid % 64;
  const int wm = wave / 2;
  const int wn = wave % 2;
  const int i = lane % 32;
  const int h = lane / 32;
  const int ra = 32 * wm + i;
  const int rb = 32 * wn + i;
  const int mask = (swz_mode == KESTREL_SWZ_XOR8) ? 7 : 0;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int ch = 2 * p + h;
    const kestrel_i64x2 ca = sA->slots[ra * 8 + (ch ^ (ra & mask))];
    const kestrel_i64x2 cb = sB->slots[rb * 8 + (ch ^ (rb & mask))];
    acc->reg = __builtin_amdgcn_mfma_f32_32x32x8f16(
        __builtin_bit_cast(kestrel_f16x4, ca.x),
        __builtin_bit_cast(kestrel_f16x4, cb.x),
        acc->reg, 0, 0, 0);
    acc->reg = __builtin_amdgcn_mfma_f32_32x32x8f16(
        __builtin_bit_cast(kestrel_f16x4, ca.y),
        __builtin_bit_cast(kestrel_f16x4, cb.y),
        acc->reg, 0, 0, 0);
  }
}

// Write D = alpha * acc + beta * C for this 64x64 block in CDNA3 MFMA accumulator mapping.
__device__ __forceinline__ void kestrel_store_epilogue(
    const kestrel_acc_t* acc,
    const __half* __restrict__ C,
    __half* __restrict__ D,
    int m0,
    int n0,
    int N,
    float alpha,
    float beta) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / 64;
  const int lane = tid % 64;
  const int wm = wave / 2;
  const int wn = wave % 2;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const int row = m0 + 32 * wm + 8 * (g / 4) + 4 * (lane / 32) + (g % 4);
    const int col = n0 + 32 * wn + (lane % 32);
    const size_t idx = static_cast<size_t>(row) * N + col;
    const float val = alpha * acc->reg[g] + beta * __half2float(C[idx]);
    D[idx] = __float2half(val);
  }
}
