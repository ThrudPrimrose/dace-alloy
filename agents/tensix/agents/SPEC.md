<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Tenstorrent Blackhole kernels: task spec (tt-metal 0.63)

You write the DEVICE kernels of one tt-metal program for a Tenstorrent Blackhole p150 card running tt-metal / ttnn
0.63 (container `daisytuner/x64-tenstorrent:0.63.0-latest`). The host side is fixed and written by us: it creates the
tensors, circular buffers and runtime arguments below, runs your kernels on ONE Tensix core through
`ttnn.generic_op`, and compares the output with a float64 reference. There is no physical device here (no execution during generation); when `build_check` is available, it statically
cross-compiles your kernels offline against `tt-metal` v0.63.0 and `tt-llk` headers. Write carefully, and say what you
are unsure of.

## Deliverables (in your folder)

- `reader.cpp`: data-movement kernel (RISC-V BRISC) that reads input tiles from DRAM into circular buffers.
- `compute.cpp`: compute kernel (TRISC) that computes the result tiles.
- `writer.cpp`: data-movement kernel (NCRISC) that writes output tiles to DRAM.
- `config.json`: `{"fp32_dest_acc_en": bool, "math_approx_mode": bool, "math_fidelity": "HiFi4|HiFi3|HiFi2|LoFi",
  "unpack_to_dest_fp32": [cb indices], "extra_cbs": [{"index": int, "tiles": int, "format": "float32|bfloat16"}]}`.
  `math_fidelity` (default HiFi2) sets how many passes the FPU multiplier takes over each product's mantissa bits:
  fewer run faster and lose precision. Use HiFi2, and HiFi3 when an f32 operand is multiplied on the FPU
  (`mul_tiles`, `matmul_tiles`): on ttsim f32 matmul errs 0.42 at LoFi, 1.1e-2 at HiFi2, 2.5e-3 at HiFi3. SFPU work
  reads the same at any fidelity. `python -m alloy.isa lookup tensix <op> <dtype>` gives each FPU op's error per fidelity.
- `NOTES.md`: your design in a few lines, and every API spelling you are unsure of.
- `QUESTIONS.md`: anything you would ask the owner instead of guessing (leave empty if none).

Each `.cpp` is a complete kernel source: includes plus `void kernel_main()` (data movement) or the compute kernel entry
point that tt-metal 0.63 expects.

## The fixed host contract

All tensors are interleaved in DRAM, TILE layout (32x32 tiles), one Tensix core.

### Elementwise kernels (fuse_diamond, tsvc_2_s451, transc_log_wide)

- Data: float32, n = 1,048,576 elements = 1024 tiles per array.
- Circular buffers created by the host: CB 0 = input 0, CB 1 = input 1 (only if the kernel has two inputs), CB 16 =
  output; each holds 2 tiles, float32. More CBs only via `extra_cbs` in config.json.
- Reader: runtime args `[num_tiles, in0_addr, in1_addr?]`; compile-time args = `TensorAccessorArgs` of input 0
  followed by those of input 1 (so input 1's accessor args start at the offset equal to input 0's count).
- Writer: runtime args `[num_tiles, out_addr]`; compile-time args = `TensorAccessorArgs` of the output.
- Compute: runtime args `[num_tiles]`.

Kernels:
1. `fuse_diamond`: one input `a`; `t = a*a; u = t + 1; v = t - 1; out = u*v`. Inputs uniform in [-2, 2].
   Tolerance |got - ref| <= 1e-5 + 1e-3 |ref|.
2. `tsvc_2_s451`: inputs `b` (CB 0) and `c` (CB 1); `out = sin(b) + cos(c)`. Inputs uniform in [-pi, pi].
   Tolerance |got - ref| <= 1e-5 + 1e-3 |ref|.
3. `transc_log_wide`: one input `x`; `out = log(x)`, x uniform in log-space over [1e-3, 1e3].
   Tolerance |got - ref| <= 1e-5 + 1e-3 |ref|.

### Tile matmul

- `C = A x B`, A is M x K, B is K x N, M = N = K = 512 (16 x 16 tiles each). A and B are bfloat16, C is float32
  (accumulate in float32).
- CBs: CB 0 = A tiles (bfloat16), CB 1 = B tiles (bfloat16), CB 16 = C tiles (float32); 2 tiles each by default; more
  or larger via `extra_cbs` (to resize CB 0/1/16, list them there with the new tile count).
- Reader: runtime args `[Mt, Kt, Nt, a_addr, b_addr]`; compile-time args = accessor args of A then of B. A and B
  tiles are row-major in tile index (tile (i, j) of A has index i*Kt + j).
- Writer: runtime args `[num_out_tiles, c_addr]` (= Mt*Nt, tile index i*Nt + j); compile-time = accessor args of C.
- Compute: runtime args `[Mt, Kt, Nt]`.
- Tolerance: relative Frobenius error <= 1e-2 against the float64 product of the bfloat16-rounded A and B.

### Eval tasks (agents/tasks.json): the whole device

Each task is one bench kernel as a program over whole arrays (`name = expression` lines; `sum(e)` adds every element
of `e` into one value). Its inputs, in the order the task lists them, are float32 arrays of 1,048,576 elements
(1024 tiles), drawn uniformly from each input's range. Your three kernels run on EVERY Tensix core of the device's
compute grid (`compute_with_storage_grid_size()`); the host splits the 1024 tiles into contiguous ranges, as even as
possible, one per core (every core gets at least one tile). Core index = y * grid_x + x.

- Circular buffers on every core: CB 0, 1, 2 = inputs 0, 1, 2 (as many as the task has), CB 16 = output; each holds
  2 tiles, float32. More CBs only via `extra_cbs` in config.json.
- Reader: runtime args `[num_tiles, start_tile, in0_addr, in1_addr?, in2_addr?]`: this core reads tiles
  `start_tile .. start_tile + num_tiles - 1` of each input; compile-time args = `TensorAccessorArgs` of each input in
  order (input k's start at the sum of the earlier inputs' counts).
- Compute: runtime args `[num_tiles]`.
- A map task writes output tiles at the same indices. Writer: runtime args `[num_tiles, start_tile, out_addr]`;
  compile-time args = `TensorAccessorArgs` of the output.
- A reduce task writes ONE tile per core, float32 partial sums, at output tile index = the core's index; the host
  adds every element of every core's tile in float64, and that sum is the result (any split of the terms is fine).
  Writer: runtime args `[1, core_index, out_addr]`; compile-time args = `TensorAccessorArgs` of the output.
- Tolerance: |got - ref| <= 1e-5 + 1e-3 |ref| for every element, where ref is the float64 program on the float32
  inputs; a reduce task's result may also drift by 2^-23 * sqrt(1,048,576) |ref| (fp32 reassociation, the bench's
  allowance).
- Time: the median of 5 runs of the whole program, compared with the same program in ttnn's stock ops on the same
  device (also the whole grid).

## Scoring

Correct first (within tolerance), then device time per run (median of 5 runs, measured by the host). A kernel that
fails to compile or is wrong scores zero.

### E3 tasks (`e3/tasks.json`)

The four frozen E3 tasks run on one Tensix core (interleaved DRAM, TILE layout, 32x32 tiles) and match the GPU and
SoftHier E3 suite:

- `e3_gemm`: `D = 1.5 * (A @ B) + 1.2 * C`, A and B 512 x 512 bfloat16 (16 x 16 tiles), C and D 512 x 512 float32.
  CB 0 = A (bf16), CB 1 = B (bf16), CB 2 = C (f32), CB 16 = D (f32). Reader runtime args
  `[Mt, Kt, Nt, a_addr, b_addr, c_addr]`; writer `[Mt * Nt, d_addr]`; compute `[Mt, Kt, Nt]`.
  Tolerance: relative Frobenius error <= 1e-2 against float64 reference.
- `e3_dual_gemm`: `C = A @ B` and `E = A @ D`, A, B, D 512 x 512 bfloat16 (16 x 16 tiles), stacked output `CE`
  1024 x 512 float32 (C in the first 256 tiles, E in the next 256 tiles). CB 0 = A (bf16), CB 1 = B (bf16),
  CB 2 = D (bf16), CB 16 = CE (f32). Reader `[Mt, Kt, Nt, a_addr, b_addr, d_addr]`; writer `[2 * Mt * Nt, ce_addr]`;
  compute `[Mt, Kt, Nt]`. Tolerance: relative Frobenius error <= 1e-2.
- `e3_attention`: `O = softmax(Q @ K^T / 8) @ V` (non-causal, one head), Q, K, V 512 x 64 bfloat16 (16 x 2 tiles),
  O 512 x 64 float32 (16 x 2 tiles). CB 0 = Q (bf16), CB 1 = K (bf16), CB 2 = V (bf16), CB 16 = O (f32).
  Reader `[Sq_t, D_t, q_addr, k_addr, v_addr]` (`Sq_t = 16`, `D_t = 2`); writer `[Sq_t * D_t, o_addr]`;
  compute `[Sq_t, D_t]`. Tolerance: relative Frobenius error <= 2e-2.
- `e3_graupel`: ICON graupel conversion rates (`exp`, fractional `pow`, `sqrt` in float32) over 1,024 cells (1 tile per
  field). Input `state` is 9 tiles (288 x 32 float32: `p, rho, t, qv, qc, qi, qr, qs, qg`), output `sx2x` is 36 tiles
  (1,152 x 32 float32: rate `6*a + b` from hydrometeor `a` to `b`). CB 0 = state (f32), CB 16 = sx2x (f32).
  Reader `[9, state_addr]`; writer `[36, out_addr]`; compute `[1]`. The exact per-cell formulas and constants are in
  `graupel_ref.h` (read it with `read_file`).
  Tolerance: `|got - ref| <= 1e-5 + 1e-3 |ref|` per element.
