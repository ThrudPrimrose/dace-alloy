<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# MI300A (HIP, gfx942) kernels: task spec

You write one HIP C++ kernel for MI300A (HIP, gfx942). The host side is fixed and written by us (`agents/accel/driver.cpp` and
`host.py`): it places the task's inputs, calls your kernel once to warm up and then 10 times, times each call, reads
the output back, and compares it with a float64 reference. Nothing runs your kernel during your run.

## The machine

- One AMD Instinct MI300A APU: a CDNA 3 GPU (gfx942, 228 compute units, wavefront 64) sharing 128 GB HBM3 with 24
  Zen 4 cores. The kernel runs on the GPU; the host is ours.
- Build: `hipcc -O3 -std=c++17 --offload-arch=gfx942 -DALLOY_HIP -x hip driver.cpp kernel.hip` (ROCm 7.2). You may
  use every gfx942 feature the HIP headers and builtins give (MFMA matrix instructions through
  `__builtin_amdgcn_mfma_*`, LDS, wavefront intrinsics). No libraries: no rocBLAS, hipBLASLt, MIOpen, composable
  kernels, or rocWMMA; only the HIP runtime and its headers.

## Deliverables (in your folder)

- `kernel.hip`: the kernel, with any includes and helpers it needs, defining

      extern "C" void alloy_kernel(const void* in0, const void* in1, const void* in2, void* out, int n);

  (in C, without `extern "C"`). Do not define `main`.
- `NOTES.md`: your design in a few lines.

## The fixed host contract

- `alloy_kernel` is a host function: it launches your kernels (`<<<...>>>` or `hipLaunchKernelGGL`, default
  stream) and may return before they finish; the host synchronizes after it. `in0`, `in1`, `in2`, `out` are device
  pointers (`hipMalloc`); the f16 arrays are `__half` (`hip/hip_fp16.h`).
- `in0`, `in1`, `in2`: the task's inputs in the order below (null for a missing one). `out`: the output, zero before
  the first call. Every call must write the whole output from the inputs alone: the host checks the output of the
  last of the 101 calls of each run, so a kernel that accumulates into `out` across calls is wrong.
- Time: 5 runs, each a separate process of one warm-up and 100 timed calls; the median of the run medians (GPU:
  events around the call on the default stream; CPU: wall clock), against our plain reference kernel of the task on
  the same machine.

## Eval tasks (tasks.json)

The paper's E3 kernels, HPCAgent-Bench's `cypress_gemm`, `cypress_dual_gemm`, `cypress_flash_attention` and
`icon_graupel_rates`. The f16 tasks draw every input uniformly from [-1, 1] (seeded) and accumulate in f32 as you
choose; their bound is max |got - ref| / max |ref| <= 1e-3 (attention: 2e-3), ref the float64 result on the f16
inputs. All arrays are row-major.

- `e3_gemm`: D = 1.5 A B + 1.2 C, A, B, C, D 4096 x 4096 f16; `in0` = A, `in1` = B, `in2` = C, `out` = D, `n` = 4096.
- `e3_dual_gemm`: C = A B and E = A D, all 4096 x 4096 f16; `in0` = A, `in1` = B, `in2` = D; `out` holds C
  (4096 x 4096 values), then E; `n` = 4096.
- `e3_attention`: O = softmax(Q K^T / 8) V over the keys (non-causal), for 16 heads; Q, K, V, O are 16 x 4096 x 64 f16
  (head, sequence, head dimension); `in0` = Q, `in1` = K, `in2` = V, `out` = O, `n` = 4096 (the sequence length; the
  head dimension is 64).
- `e3_graupel`: ICON's graupel conversion rates (`exp`, fractional powers, `sqrt` in f32) for `n` = 2,949,120 cells (32,768 columns x 90 levels)
  (8,192 columns x 90 levels of the bench's initializer). `in0` holds 9 float32 arrays of `n` cells, one after the
  other: `p` (Pa), `rho` (kg/m3), `t` (K), `qv`, `qc`, `qi`, `qr`, `qs`, `qg` (kg/kg); `out` holds 36 arrays of `n`
  float32 rates, array 6a + b the rate (mg per kg of air per second) from category a to b, with rain 0, ice 1, snow 2,
  graupel 3, cloud 4, vapour 5; dt = 30 s, nc = 1e8 m-3. The exact per-cell formulas and constants are in
  `graupel_ref.h` (read it with `read_file`; equivalent to `icon_graupel_rates_numpy.py`). Bound:
  |got - ref| <= 1e-5 + 1e-3 |ref| for every rate of every cell.
