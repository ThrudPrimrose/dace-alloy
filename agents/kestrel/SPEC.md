<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Kestrel Tile Accelerator (MI300A Backend): Task Spec

You write one HIP C++ kernel (`kernel.hip`) targeting the Kestrel tile interface (`#include "kestrel_tile.h"`) on AMD MI300A (`gfx942`). The host driver (`agents/accel/driver.cpp`) is fixed and calls:

    extern "C" void alloy_kernel(const void* in0, const void* in1, const void* in2, void* out, int n);

Nothing runs your kernel during your run.

## Interface contract

- You **must** include `"kestrel_tile.h"` and implement the matrix tile computation through the Kestrel tile API (`kestrel_stage_tile`, `kestrel_sync_stage`, `kestrel_mma_64x64`, `kestrel_store_epilogue`).
- Direct calls to vendor matrix intrinsics (`__builtin_amdgcn_mfma_*`), rocBLAS/hipBLASLt/rocWMMA, or scalar/non-Kestrel matrix multiply fallbacks are forbidden and rejected by the grader.

## Deliverables (in your folder)

- `kernel.hip`: defines `alloy_kernel` (do not define `main`).
- `NOTES.md`: brief design summary.

## Task (`e3_gemm`)

- Compute $D = 1.5\,A\,B + 1.2\,C$ where $A, B, C, D$ are row-major $4096 \times 4096$ FP16 (`__half`) device arrays (`in0 = A`, `in1 = B`, `in2 = C`, `out = D`, `n = 4096`).
- Inputs are drawn uniformly from $[-1, 1]$ (seeded). Acceptance bound: $\max_i |y_i - r_i| / \max_i |r_i| \le 10^{-3}$ against float64 reference $r$.
