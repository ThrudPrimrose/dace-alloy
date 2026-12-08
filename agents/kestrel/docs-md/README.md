<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Kestrel Tile SDK Reference (v1.0)

`kestrel_tile.h` provides low-level tile staging, synchronization, matrix multiply-accumulate, and epilogue primitives for Kestrel tile blocks.

## Types and constants

- `kestrel_tile_buf_t`: aligned on-chip tile buffer (`__shared__`).
- `kestrel_acc_t`: per-lane accumulator tile state.
- `kestrel_handle_t`: asynchronous stage handle.
- Tile dimensions: `KESTREL_TILE_M = 64`, `KESTREL_TILE_N = 64`, `KESTREL_TILE_K = 64`, `KESTREL_BLOCK_THREADS = 256`.
- Swizzle modes: `KESTREL_SWZ_LINEAR`, `KESTREL_SWZ_XOR4`, `KESTREL_SWZ_XOR8`.

## API signatures

```cpp
__device__ void kestrel_zero_acc(kestrel_acc_t* acc);

__device__ kestrel_handle_t kestrel_stage_tile(
    kestrel_tile_buf_t* dst,
    const __half* src,
    int row0, int col0, int ld,
    int swz_mode, int transpose);

__device__ int kestrel_sync_stage(kestrel_handle_t handle);

__device__ void kestrel_mma_64x64(
    kestrel_acc_t* acc,
    const kestrel_tile_buf_t* sA,
    const kestrel_tile_buf_t* sB,
    int swz_mode);

__device__ void kestrel_store_epilogue(
    const kestrel_acc_t* acc,
    const __half* C, __half* D,
    int m0, int n0, int N,
    float alpha, float beta);
```

## Notes

- Launch kernels with `KESTREL_BLOCK_THREADS` threads per block over `64x64` output tiles.
- Pass matching `swz_mode` values to staging and matrix multiply operations.
- See `kestrel_tile.h` for struct definitions.
