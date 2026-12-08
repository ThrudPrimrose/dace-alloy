---
name: alloy-isa
description: "Ask alloy_isa before writing code for a specific processor: SIMD intrinsics (AVX2, AVX-512, Neon, SVE, RVV, SME), GPU device code and matrix-core kernels (GH200: wgmma and TMA; MI300A and MI250X: MFMA and LDS), Tenstorrent Tensix tile kernels, or SoftHier kernels (RedMulE, iDMA, Spatz). One request names the target, the operation (load, store, elementwise math and functions such as exp or sin, reductions, scan, mma, copy, wait, barrier) and your operands; the answer is tested code with its setup and the waits it needs, a tested software lowering, or a refusal that names the nearest request that works. An SDK call or intrinsic you already know (flex_dma_async_1d, _mm512_fmadd_ps) looks up its tested row, a tt-metal call (matmul_tiles, reduce_init) gives the signature the card compiles, `limits` gives the on-chip memory budgets (static and dynamic shared memory, LDS, Tensix L1 and circular buffers, TCDM), and the target's own memory names (tcdm, smem, lds) are understood."
when: Before writing intrinsics, a warp or wavefront primitive, a matrix-core (wgmma, MFMA, RedMulE, Tensix matmul_tiles) kernel, a DMA copy or its wait, a math function the compiler left scalar, or before sizing shared memory, LDS, circular buffers, or TCDM.
---
<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Checked instructions with `alloy_isa`

The compiler vectorizes most loops on its own. Write intrinsics or a matrix-core kernel only for a loop it left
slow, and check the result with the build or score tool you have. Ask `alloy_isa` instead of recalling a spelling: its answers are checked
(compiled, and run where this machine has the hardware), and a refusal says what would run instead.

Start with `command="host"`: the CPU ISAs this machine runs. Every answer's `check` says where it was checked: `run`
names the hardware or simulator it ran on (this machine, a recorded run on an MI250X, MI300A, or GH200, or ttsim),
`compiled` means built for the target and not run, and `unverified` means neither.

## One request form: `ask`

`command="ask", arguments=[<target>, <op>, --<operand> <space:dtype:shape[:layout[:swizzle]]>, ...]`

- **Targets.** `avx2`, `avx512`, `avx512_fp16` (AVX-512 with f16 arithmetic, Sapphire Rapids on; Zen 4 has none), `neon`, `sve`, `rvv` (RISC-V V 1.0, LMUL 1), `sme`; `sm90` (GH200's H100); `gfx90a` (MI200, the MI250X);
  `gfx942` (MI300A); `tensix`; `softhier` (SoftHier v1 on the GVSoC simulator). `tile`, `ask`, and `ask-all` also
  take the machine or toolkit name: `gh200`, `hopper`, `cuda` mean `sm90`; `mi300a`, `cdna3`, `hip` mean `gfx942`;
  `blackhole` means `tensix`. `reverse` answers a PTX `wgmma`/`mma.sync` or an AMD MFMA name with the `ask` of the
  checked kernel.
- **Operations.** Six primitives on your data:
  - `load` and `store`;
  - an elementwise operation or a math function (`add`, `fma`, `exp`, `sin`, ...);
  - the reductions `reduce_add`, `reduce_min`, and `reduce_max`;
  - the inclusive prefix sum `scan_add`;
  - `mma` (D = A x B + C on tiles);
  - `copy`, which moves data between two memories.
- **Operands.** `space:dtype:shape[:layout[:swizzle]]`, for example `global:f32:4096` or
  `shared:bf16:64x64:row_major:xor:8`. Operands are named `--a --b --c` for `mma`, `--src --dst` for `copy`, and
  `--x` for the rest.
  - Spaces: `register`, `vector`, `tile_register`, `shared`, `remote`, `global`, `constant`. `remote` is another
    cluster's TCDM (`softhier`, over iDMA) or another core's L1 (`tensix`, over the NoC). The target's own names work
    too: `tcdm`/`local` and `hbm` on `softhier`, `smem` and `gmem` on `sm90`, `lds` and `agpr` on the AMD GPUs, `cb`,
    `dram`, and `dst` on `tensix`; an unknown name lists the ones the target takes.
  - Layouts: `row_major`, `col_major`.
  - Swizzles: `none`, `b32`, `b64`, `b128` (the TMA swizzles of `sm90`), `xor:8` (the LDS swizzle of CDNA).
  - Any 2-D layout as relayout operations on array `x` (dace-relayout's JSON): `--<operand>-layout '<JSON>'`, for
    example `--a-layout '[{"action": "permute", "array": "x", "order": ["i1", "i0"]}]'` (in `ask-all`:
    `a_layout=<JSON>` or `a_layout=@file.json`). The lookup compares every operand by its index map, so two
    spellings of one map are one layout: `b128` on 128-byte rows is `xor:8`, and the answer notes the rename.
  - The shape is the extent of your data, not of one register. A `broadcast` takes its scalar source as
    `--x register:f64` (or `register:f64:1`).
- **Options.** `--unit <name>` pins an implementation, for example `--unit tma`. `--max-ulp` bounds a math
  function's error.

The answer has one of three states:

- **feasible**: the unit that runs it, the `steps` with how often each runs (`6 x vector: _mm512_add_ps`), the
  `setup` (the exact `build` line; on a CPU the `header` and the compiler `flags`; on AVX-512 the row's `masked`
  form for the last block and the `mask` k it takes; on a GPU the tensor map, shared-memory size and alignment,
  launch, and the FP8 encoding), the `code` to copy, and the `check` (above).
  - The `code` is self-contained: a GPU, SME, or tile answer carries the helper functions it calls inline, trimmed
    to the requested type and shape, followed by the kernel or device function. There is no Alloy header to
    include: save the code under the file name the `build` line names and run that line.
  - On a CPU the `code` is one C statement on the operand names of the row's signature (`v = _mm512_add_pd(a,
    b);`); a math function's `code` is its kernel with its includes.
- **infeasible**: the `reason`; the `nearest` requests the target takes, so ask one of them; the `block` the shape
  must be a whole multiple of; and the `fix` for the rest (a mask, a scalar remainder loop, padding, another swizzle).
- **invalid**: the request itself is malformed (operands missing, shapes that do not chain, mixed types). The answer
  says what was expected.

`command="ask-all"` takes several requests, one per argument (`"copy src=global:f16:256x256
dst=shared:f16:64x64:row_major:xor:8"`, `"mma a=... b=... c=..."`), as one kernel. The answer says which copy fills
which mma operand, or why they do not combine.

## Asynchronous work: `wait` and `fence`

A TMA copy, a `wgmma`, and the CDNA LDS copy run asynchronously: their answer has an `async` line with the token that
completes the work, the `wait` request for it, and the fences that must come before the issue. Reading the result
before the wait is a race, and issuing without the fence reads stale data.

- `command="ask", arguments=["sm90", "wait", "--on", "mbarrier"]` gives the wait's instruction. Tokens: `mbarrier`
  (TMA load), `bulk_group` (TMA store), `cp_async_group`, `wgmma_group` on `sm90`; `vmcnt` (global loads, LDS DMA)
  and `lgkmcnt` (LDS) on `gfx90a` and `gfx942`; `noc` and `cb` on `tensix`; `idma` and `redmule` on `softhier`.
- `command="ask", arguments=["sm90", "fence", "--kind", "proxy"]`: `proxy` (thread writes to shared memory, or an
  mbarrier's init, before TMA or `wgmma` reads them) and `operand` (before a `wgmma` after touching its accumulator
  registers) exist on `sm90` only; the AMD GPUs order these in hardware or with `__syncthreads`.
- In `ask-all`, list the waits and fences between the requests (`"fence kind=proxy"`, `"wait on=mbarrier"`). A list
  that states none gets them back in order (`order:` lines); a list that states some must state all, and a request
  that reads before its wait, or issues without its fence, is refused with the missing request and where it goes.
- Double buffering: give each copy `stage=0` or `stage=1` (`"copy src=... dst=... stage=1"`), A and Bt once per
  stage. The mma then runs the two-stage tile kernel: stage 1 loads while stage 0 multiplies, so a stage-1 copy's wait
  goes after the mma. A wait on a group token (`bulk_group`, `cp_async_group`, `wgmma_group`, `vmcnt`, `lgkmcnt`)
  takes `depth=N` (`--depth N` in `ask`): N newer groups stay in flight. An `mbarrier` has no depth; each stage has
  its own.

## What each target runs

- **CPUs** (`avx2`, `avx512`, `neon`, `sve`, `rvv`). Data is one run of elements (`vector:f32:96`); a 2-D shape is refused,
  and the flattened run is offered as nearest. A length that is not a whole multiple of the lanes is refused with the
  multiples below and above, and with how to finish: a mask on AVX-512 and SVE, a scalar remainder loop on AVX2 and
  NEON. `ask avx512 load` (or `store`, `gen_mask`) shows the masked spelling and how to build the mask. A reduction
  over many registers combines lane-wise, then once across lanes; a scan carries the last lane of each register into
  the next. On `sve` the lane count is known at run time only: a request for N elements (`vector:f64:64`) is
  answered as one `svwhilelt` loop, on `rvv` as one `vsetvl` loop. `reduce_add` and `scan_add` reassociate, so they need permission to; min and max
  are exact. A CPU has no matrix unit: `mma` is a row-wise FMA tile in the ISA's own intrinsics (4 rows of C, one
  vector register per row; each k broadcasts A[i][k] and multiply-adds row k of B), on row-major arrays in global
  memory: `--a global:f64:64x64 --b global:f64:64x64 --c global:f64:64x64` (D = A x B + C). M takes multiples of 4
  and N whole vectors (any N on `sve`).
- **`sme`.** FMOPA outer products into ZA, f32 (`za0.s`) or f64 (`za0.d`, SME_F64F64). No evaluated CPU has SME, so the answer is checked by compiling and
  under an emulator.
- **`sm90`** (GH200). `copy` from global to shared is a TMA load: a tensor map, a 128B swizzle (`b128`), an
  mbarrier, and 1024-byte alignment. `mma` is `wgmma` on one warpgroup (128 threads) per 64 rows. B is held
  transposed (N rows of K) because wgmma reads both inputs K-contiguous. Two kernels (64x64 on m64n64, 128x128 on
  m64n128); the answer ranks them for the asked shape (least padding, then fewest wgmma, then fewest accumulator
  registers) and runs the first. The rank is derived from the shapes, not measured.
- **`gfx90a`** (MI200) **and `gfx942`** (MI300A). `copy` from global to LDS is two 16-byte loads per thread, each
  chunk c of row r stored at slot c ^ (r % 8) (`xor:8`). `mma` is a 32x32 MFMA per wave64, four waves per 64x64
  block. An f16 or bf16 B may be K rows of N (`--b shared:f16:64x64:row_major:xor:8`: each lane gathers its K values
  from LDS rows); an FP8 B is held transposed. `--in f16 --acc f16` reads and writes C and D as f16 and accumulates
  in f32. `lookup hip mma f16` answers with both: B as K x N, C and D f16.
- **Matrix types on the GPUs.**
  - `--in f16` and `bf16` run on `sm90`, `gfx942`, and `gfx90a`.
  - `e4m3` and `e5m2` (FP8) run on `sm90` and `gfx942`; MI200 (`gfx90a`) has no FP8.
  - `--in f64` with `--acc f64` runs on `gfx942` and `gfx90a` only: 2 x 2 `v_mfma_f64_16x16x4f64` per wave64, f64
    accumulators, K a multiple of 16. Hopper's tensor cores have no f64 here.
  - Otherwise the accumulator is f32 (on `gfx942` and `gfx90a` C and D may be f16, see above). K is a multiple of 64 for the 16-bit types and of 128 for FP8: every K block is
    one row of 128 bytes.
  - FP8 is encoded differently per GPU, and the answer names the encoding: gfx942 reads FNUZ (no infinity, no
    negative zero, bias 8 or 16), sm90 reads OCP (bias 7 or 15). Convert with the type the answer names
    (`__hip_fp8_e4m3_fnuz`, `__nv_fp8_e4m3`), never by reinterpreting bytes from the other GPU.
- **`tensix`** (`tt-metal` 0.63). 32x32 tiles in DST: SFPU rows keep f32, FPU rows (`add_tiles`, 6-arg `matmul_tiles(c0, c1, i0, i1, dst, false)`, `reduce_tile`) read TF32 sources. Compute kernels (`TRISC`) use `namespace NAMESPACE { void MAIN { ... } }` and `#include "compute_kernel_api/..."` (including `common.h`, `tile_move_copy.h`, `eltwise_unary/eltwise_unary.h` for `init_sfpu`, `eltwise_binary.h` for `binary_op_init_common`, and root `compute_kernel_api.h` for `log_tile`/`abs_tile`/`tanh_tile`; never `api/compute/`, `compute_kernel_api/eltwise_unary/log.h`, or `void kernel_main()`). Reader/writer dataflow kernels use `void kernel_main() { ... }` and `#include "dataflow_api.h"` (which declares `TensorAccessor` and `TensorAccessorArgs`; never `#include "tensor_accessor.h"`). The answer gives the tile calls, headers, and scaffolding; `command="lookup", arguments=["tensix", "<op>", "f32"]` prints the error each row measured on the simulator and card. `reduce_add` and `reduce_max` take `dim=row` (one value per row, in column 0), `dim=col` (one per column, in row 0), or `dim=all` (one value, the default); `--dim` in `ask`.
- **`softhier`.** SoftHier v1, a 2 x 2 mesh of clusters on the GVSoC simulator (not hardware). Data a kernel computes
  on sits in the cluster's TCDM (`shared`); HBM (`global`) and other clusters' TCDM are reached only by iDMA. Vector
  operations (`load`, `store`, `add`, `mul`, `fma`, `reduce_add`, `reduce_max`, f32 and f16) are RVV loops on the
  Spatz unit whose last `vsetvl` strip is the tail; `copy` between `global` and `shared` is an iDMA transfer (`wait
  --on idma`); `mma` is an f16 RedMulE product (`wait --on redmule`); `barrier --kind cluster` or `global`. The
  answer's code compiles alone with its `build` line; the SDK headers define functions, so the kernel and `main` share
  one file (`program`), and `arch` writes the configuration's header into the SDK first.

## The machine: `model`

`command="model", arguments=["<target>"]` maps the one abstract machine (global memory, the on-chip scratchpad
`shared`, registers, tile registers, a vector and a matrix unit) and its operations to that target's spelling: which
memory `shared` is, which instructions `copy` and `mma` issue, and which `wait` token completes them.

## Memory budgets: `limits`

`command="limits", arguments=["tensix", "--static", "<bytes>", "--dynamic", "<bytes>"]` (also `ask <target> limits`)
lists the on-chip memory a kernel may use, with the source of each number, and with byte counts says per budget
whether they fit or by how much they are over (exit 2). Static bytes are sized at compile time (`__shared__` arrays,
`CreateCircularBuffer`), dynamic ones at launch (`extern __shared__` with the launch's byte count, L1 buffers):

- `sm90` (`gh200`): 48 KB static per block; 48 KB static plus dynamic by default; 227 KB after
  `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`, dynamic only above 48 KB.
- `gfx942` (`mi300a`), `gfx90a`: 64 KB of LDS per workgroup, static plus dynamic; no opt-in raises it.
- `tensix` (`blackhole`): every circular buffer and L1 buffer of a core shares its L1 (1536 KB less the firmware's
  reserve); at most 32 circular buffers (indices 0 to 31). Keep inputs and outputs in DRAM and stream tiles.
- `softhier`: 1 MB of TCDM per cluster, offsets 0 to 0xFFFFF.

## Short forms

- `command="lookup", arguments=["avx2", "fma", "f64"]`: one op's intrinsic, signature, traps, and cost (llvm-mca
  latency and throughput). An op with no single intrinsic prints a recipe and its `code`: copy that, since it holds
  the operand order. An intrinsic or SDK call in place of the op (`_mm512_add_pd`, `flex_dma_async_1d`) answers its
  op's row; left out, the element type is listed (a SoftHier copy, wait or barrier needs none).
- `command="lookup", arguments=["hip", "reduce_add", "f32"]`: a device row of HIP or CUDA at its element type.
  - Rows: `fma`, `exp_fast`, `sin_fast`, `div_fast`, `rsqrt`, the reductions and `scan_add`, `broadcast`,
    `ballot_count` (lanes whose predicate holds), `add_half2`, `load_wide`, `atomic_add` in f32; in `f16` and
    `bf16`: `load`, `store` (one element, with `__half2float`, `__float2half_rn` or the bf16 forms), `load_x2`,
    `store_x2` (a pair, `__half22float2`, `__floats2half2_rn`), and `load_wide`, `store_wide` (8 elements in one
    16-byte access).
  - `command="ask", arguments=["sm90", "load", "--x", "global:f16:4096"]` moves global data: the widest of those
    rows whose elements per thread divide the extent, with how many threads run it.
  - A wavefront has 64 lanes on MI200 and MI300A. The row's code names `lanes` (= `warpSize`), `lane` (=
    `threadIdx.x % warpSize`, the lane in its warp), `v` (the lane's input), and `out`; the answer's `bind:` line
    says so, and a reduction loops from `lanes / 2`.
  - `lookup` takes the dialect (`hip`, `cuda`). `tile` and `ask` take the arch (`gfx90a`, `gfx942`, `sm90`), and
    matrix instructions (`mfma`, `wgmma`) are answered there.
- `command="kernel", arguments=["avx512", "sin", "f64"]`: a math function as C to paste in place of the library
  call. Functions: `sin`, `cos`, `tan`, `exp`, `exp2`, `exp10`, `expm1`, `log`, `log2`, `log10`, `log1p`, `pow`,
  `atan`, `asin`, `acos`, `sinh`, `cosh`, `tanh`, `fmod`. Add `<math.h>` and the ISA's header. Each rung lists its
  measured ulp:
  - `strict` gives libm's special values through one cold branch, and is a compile error under `-ffast-math`.
  - `relaxed` has no branch and needs finite inputs in its range.
  - `fast` gives about half the digits.
  - Ask by bound, not by rung: `"--max-ulp", "100"`, or `"--max-abs", "1e-9"`, returns the cheapest kernel that
    holds it.
- `command="time", arguments=["avx512", "sin", "f64"]`: nanoseconds per element of each rung and the library calls,
  measured here.
- `command="tile", arguments=["gfx90a", "gemm", "128", "128", "128", "--in", "bf16", "--acc", "f32"]`: a complete
  matrix-tile program, with its steps, layout, and build line.
- `command="reverse", arguments=["vfmadd231pd"]`: what a CPU instruction or a vector-library symbol
  (`_ZGVdN4v_sin`, `__svml_sin8`) computes. GPU assembly is not indexed: for that, ask the arch. A tt-metal kernel
  call (`matmul_tiles`, `mul_unary_tile`, `noc_async_read_tile`) gives its exact signature and header in tt-metal
  0.63, the card's, with the inits that header declares; a name 0.63 lacks gives the nearest it has.
- `command="assist", arguments=["svexpa_f64"]`: what a hardware assist (`vscalefpd`, `svexpa`, `vrcpps`) helps with.
- `command="tiers", arguments=["sin"]`: the bare polynomials and their error, as a reference; take `kernel` for code.
- `command="skeleton", arguments=["avx512", "<schedule>", "f64"]`: a loop in a legal schedule; `command="schedule",
  arguments=["avx512"]` lists them.
