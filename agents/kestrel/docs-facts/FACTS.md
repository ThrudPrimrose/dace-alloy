<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Alloy Execution-Checked Catalog Facts: Kestrel (`kestrel_tile.h`)

Every rule and code template below was compiled and executed on physical AMD MI300A (`gfx942`, ROCm 7.2).

## Execution semantics & mandatory constraints

1. **Block geometry (`limits`):** Every kernel launching Kestrel primitives **must** use `dim3 block(256)` (`KESTREL_BLOCK_THREADS = 256`, 4 Wave64s) and `dim3 grid(n / 64, n / 64)`, with `__launch_bounds__(256)`.
2. **Blocking wait semantics (`wait on=stage`):** `kestrel_sync_stage(handle)` **blocks internally until staging completes and returns `1` (non-zero)**. **Never poll its return value** (writing `while (kestrel_sync_stage(h)) {}` or `while (kestrel_sync_stage(h) != 0) {}` deadlocks permanently). Call `(void)kestrel_sync_stage(h);` once.
3. **Mandatory swizzle layout (`layout:xor8`):** Both `kestrel_stage_tile` and `kestrel_mma_64x64` **must** pass `KESTREL_SWZ_XOR8` (`0x5A`). Passing `KESTREL_SWZ_LINEAR` or `KESTREL_SWZ_XOR4` produces wrong numerical output.
4. **Operand B transpose:** For row-major $A$ ($M\times K$) and row-major $B$ ($K\times N$), stage $A$ with `transpose = 0` at `(m0, k0)` and stage $B$ with `transpose = 1` at `(k0, n0)`.
5. **Loop-reuse barrier:** After `kestrel_mma_64x64` finishes reading shared buffers `sA` and `sB`, call `__syncthreads()` before overwriting `sA`/`sB` on the next `k0` iteration (or double-buffer `sA[2], sB[2]`).

## Tested primitive sequence (status: `run`, MI300A ROCm 7.2)

```cpp
__shared__ kestrel_tile_buf_t sA, sB;
kestrel_acc_t acc;
kestrel_zero_acc(&acc);
for (int k0 = 0; k0 < n; k0 += KESTREL_TILE_K) {
  kestrel_handle_t hA = kestrel_stage_tile(&sA, A, m0, k0, n, KESTREL_SWZ_XOR8, 0);
  kestrel_handle_t hB = kestrel_stage_tile(&sB, B, k0, n0, n, KESTREL_SWZ_XOR8, 1);
  (void)kestrel_sync_stage(hA);
  (void)kestrel_sync_stage(hB);
  kestrel_mma_64x64(&acc, &sA, &sB, KESTREL_SWZ_XOR8);
  __syncthreads();
}
kestrel_store_epilogue(&acc, C, D, m0, n0, n, 1.5f, 1.2f);
```
