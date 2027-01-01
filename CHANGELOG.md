<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## Unreleased

**Fixes**

- **`avx512_fp16`.** Reductions, scans, math functions and loop skeletons now use the AVX-512 code. Before, the lookup
  gave code that did not compile, or failed with a bare name.
- **Two-stage kernels.** `ask-all` checks the copies of a two-stage list against the 64x64 kernel it returns. It took
  128-row copies before and refused the right ones.
- **Error bounds.** `ask` refuses `--max-ulp` and `--max-abs` where no math kernel can hold them. It ignored them on
  GPU math functions, products and copies.
- **GPU math functions.** `ask` checks the space, shape and types of their operands.
- **Layouts.** `ask` refuses operands in different layouts on SoftHier and Tensix, and in every copy. It answered as if
  the layouts were equal. A Tensix tile call takes row-major tiles only. A SoftHier copy of a part does too.
- **Tensix reductions.** `dim=row` takes 32 rows at most, and `dim=col` takes 32 columns. More tiles mixed their rows.
- **Tensix `pow`.** It needs `x`, checks the tile shapes and counts every tile.
- **Tensix products.** `c` has the type of the inputs. The mixed case never ran.
- **Fast-math flags.** `--flags` knows the nvcc flags and `-ffp-model`. It also splits at spaces. An unknown spelling
  kept the answer verified.
- **TMA copies.** A 128-row copy carries the check of the 128x128 kernel.
- **Waits and fences.** `ask-all` no longer crashes on a list without a product or copy.
- **SoftHier math.** `ask` refuses f64. No check ever built it.
- **Checked defaults.** Profile mode checks the default builds before it links them. It raises an error if they
  disagree with DaCe. The bench plugin then delivers the plain program and records why.
- **Edited units.** A rerun removes a scope's old unit in the other language. Alloy refuses a scope with two units.
- **Resumed timings.** New timing settings or tolerances start the timing over.
- **Final failures.** The report drops a build that fails at the final size.
- **icx.** Alloy no longer claims that nothing vectorizes when icx reports nothing.
- **Running sizes.** Speculative mode refuses missing and unknown sizes.
- **Report reasons.** The report says why defaults run and which scopes the deadline skipped.
- **Verified mode.** It no longer times.
- **f32 ranges.** The range proof respects f32 overflow.
- **Advice.** Alloy no longer calls explicit vector code scalar.
- **Minimum and maximum of products.** Alloy checks the row it uses.
- **C integer types.** The C frontend keeps C's integer widths. Casts to `int64_t` widen. Narrow operands compute as
  `int`.
- **C logic.** `&&` and `||` give 0 or 1.
- **C helpers.** An inlined helper converts its value to its return type.
- **C temporaries.** The frontend refuses a temporary whose size the kernel changes later.
- **GPU tool records.** The episode record hashes the host and device sources.
- **Dropped picks.** The episode record says why Alloy delivered the plain program.
- **SoftHier gate.** `prepare` clears each case folder first.
- **GPU row checks.** A compile-only machine keeps a failed run.
- **Tensix tasks.** The eval set refuses partial loops and non-neutral starts.
- **Removed.** The unused memory-bandwidth estimate, `compiler_spelling` and `kernels_for` had no user.

## 0.3.1 (2026-12-30)

**Fixes**

- **Reference build.** Only a compiler's default build can be the reference. When every default failed, Alloy took the
  next build that compiled, even one with reordered sums. Alloy now stops and shows the compile errors.

## 0.3.0 (2026-12-30)

**Breaking changes**

- **Choose a DaCe.** Install `dace-alloy[dace-extended]` for every feature. Install `dace-alloy[dace]` for the ISA lookup
  and the C frontend on spcl's DaCe. Other features name the extra they need.
- **hpcagent-bench 1.2.1 and dace-extended 1.2.1** are the oldest supported releases. The plugin uses plugin API 2.
  Older bench releases refuse it.
- **Errors replace silent defaults.**
  - The tile backends refuse node properties they do not compute.
  - SoftHier programs check the name, shape and type of each input.
  - Speculative mode raises `Unverifiable` when it has no inputs. Without a manifest, the DaCe build plugin needs the
    `bench` extra. It refuses inputs with a restricted domain, as under `sqrt` or `log`.
  - A GPU SDFG refuses CPU sweep arguments.
  - A crash of Alloy's timer fails the bench episode.
- **Four environment variables are gone:** `ALLOY_BUDGET_SCALE`, `ALLOY_RESUME_DIR`, `ALLOY_MEMORY_DEVICES` and
  `ALLOY_SLEEF_PREFIX`. `api.generate` still resumes in an `out` folder it used before.
- **Episode records use schema 3.** They drop `time_stubs`, which was always 0. `generate` includes the timings.

**Wrong results fixed**

- **SoftHier max and min scans** gave one value for the whole share of the first cluster. They also lost a NaN.
- **Tensix** refuses programs it computed wrongly before:
  - a computation or copy beside the tile body, a product or a collective,
  - loops, branches and parts of an array,
  - a sum onto the old output,
  - types that float32 cannot hold,
  - a collective over some of the rows, or with a root other than 0.
- **Tensix products** keep the order of `A @ B`, whatever order declares the arrays.
- **SoftHier** refuses an int32 compare with a fraction and a collective between two types.
- **Both tile backends** refuse a node that adds to its old output.
- **C frontend.** Alloy translated some C to NumPy with another meaning:
  - It dropped the body of `if (!a[0])` and of `if (p != NULL)`.
  - It cleared one element for `memset(t, 0, sizeof(t))`.
  - It reused an index from an earlier loop that declared the same name.
  - It read `CblasConjTrans` as no transpose, and a changing loop bound only once.
  - It summed floats into a double with float precision.
  - It now refuses a helper that overwrites its own scalar argument, and a kernel that changes an array extent.
- **Intrinsic tasklets.** A loop lost its write to a local scalar that later code reads. Alloy now refuses that loop.
  A sum into a local scalar, as in a sum per row, now gets intrinsic tasklets. A body that reads back its own write sees
  the new value. An empty map runs no iteration.
- **Math approximations.** The range proof accepted a sum over a loop, a libm call inside a condition and the result of a
  library node. Alloy could then pick the `relaxed` kernel outside its range.
- **`ask` on SVE and RVV.** Loops over math functions now compile, with one or two arguments. RVV float16 loops work.
- **`ask-all` on GPUs.** A product that reads B as K rows of N takes a copy of B. It took a copy of the transpose before.
- **`ask` on SoftHier.** Math functions refuse data in HBM and data larger than the TCDM.
- **Large CPU tiles** pass their check. The check overflowed the stack before.
- **Math libraries.** A scope's private SLEEF or ArmPL no longer takes over another scope's `libmvec` calls.

**Improvements**

- **Verification.** Speculative mode runs all picks together. It returns to the defaults if that program fails, and the
  report says why. A finished child process no longer counts as crashed.
- **Resume.** Alloy builds again after a compiler changed in place.
- **SoftHier on dace-extended 1.2.** A block copy stays one 2D transfer. Alloy refuses an array shorter than one tile.
- **ISA pages.** The skill pages match the tables again. They had old error bounds and lacked the RVV f16 rows. A test now
  compares them.
- **Bench tools.** `alloy_reference` no longer offers to take HIP tasks, which it refuses.
- **SoftHier gate.** `slurm.sh` replaces `ault.sh`. It takes the host, folder and image as arguments.
- **Packaging.** The wheel contains the files behind `python -m alloy.isa model` and the tt-metal pages. Alloy, DaCe and
  the bench all come from PyPI.
- **Reports.** A reference run with a manifest says `reference`.
- **GPU answers** name the path of a library they need.
- **Documentation.** Every page is shorter and easier to read. `evals/run.sh SKILL` grades a skill page.

## 0.2.0 (2026-12-11)

- **Removed CPU/GPU source-form sweep axes** *(breaking)*: dropped `[codegen.knobs]` from `configuration_matrix.toml`
  and GPU `decl-late` candidates following DaCe extended's removal of CPU codegen knobs. Report schema bumped to v9.
- **Target directory layout** *(breaking)*: consolidated target ISA tables, harnesses, and DaCe tile lowerings under
  `alloy/targets/<target>/` (`softhier`, `tensix`, `simt`).
- **Profile mode resume & memory efficiency**: cache builds, linked programs, and chunked screening timings under
  `ALLOY_RESUME_DIR`; return verification child outputs via pickle protocol 5 out-of-band buffers; fall back to the
  largest passing preset when cache-overflow sizing fails.
- **ISA & agent improvements**: Tensix unpacker format-switch notes and default SFPI math rungs; f16 accumulation for
  CDNA GPU tiles; ROCm `amdgpu-arch` fallback; Kestrel harness and fixed-value manifest symbol handling.

## 0.1.8 (2026-12-05)

- **Tensix fidelity climbing**: grader selects the lowest passing fidelity (`LoFi` -> `HiFi4`).
- **64-bit tile offsets & math checks**: 64-bit row offsets in CPU/CDNA/Hopper MMA tiles; finite ULP spacing at
  `FLT_MAX`/`DBL_MAX`; stricter interval-arithmetic range proofs; exact dtype equality checks.
- **Performance & caching**: per-process caching of matrices, compiler banners, verdict tables, and CPU facts; atomic
  link-stub compilation; AArch64 disassembly parsing fixes.

## 0.1.7 (2026-12-04)

- **Tensix fidelity rule**: default `HiFi2` (`HiFi3` for f32 FPU multiplies) with per-fidelity error records.
- **RVV f16 & widening**: Zvfh f16 rows, `llvm-mca` costs, and widening assists (`vfw*`) with dotted-mnemonic reverse
  lookup.
- **SoftHier f16 math**: libm-free f32 polynomial rungs wrapped with scalar Zfh conversions.

## 0.1.6 (2026-12-04)

- **Remote scratchpad space (`remote`)**: cross-cluster SoftHier iDMA copy/broadcast/f16-reduce and Tensix NoC
  copy/multicast rows verified on simulators; target-specific memory space aliases in `ask`.
- **On-chip memory budgets & abstract model**: added `limits`, `model`, and tt-metal 0.63 API lookup (`reverse`/`assist`).
- **ISA lookup & `ask` improvements**: machine/toolkit target aliases (`gh200`, `mi300a`, `blackhole`), Hopper
  row-major `B` (`tnspB = 1`), lookup by intrinsic/SDK call name, and Tensix `0.63` default spellings.
- **SoftHier simulator & math fixes**: integer sign-mask splats under `-ffast-math` plus GVSoC patches for `vmv<nr>r.v`,
  `.vx` scalar capture, and chained operand slots.
- **Docs-md & E3 tooling**: index pages and cleaner PDF/ACLE extraction for vendor docs; resilient resumable E3 runners.

## 0.1.4 (2026-11-25)

- **Standalone MCP server (`alloy-mcp`)**: stdio MCP server (`[mcp]` extra) serving `alloy_profile`,
  `alloy_speculative`, `alloy_reference`, `alloy_sweep`, and `alloy_isa` via shared `alloy.isa.query`.
- **ISA expansion**: `ask rvv` (`vsetvl` loops), Tensix tile moves/transpose/tilize/untilize (`copy_tile`, `pack_tile`,
  `transpose_tile`, `tilize_block`, `pack_untilize_block`), f64 CUDA/HIP device rows, multi-register CPU/SVE
  reductions/scans, and warp-level GPU register rows.
- **Math kernel determinism**: explicit FMA fusion across compilers and flags; RVV ladder kernels; exact record gating.

## 0.1.3 (2026-11-25)

- **Algebraic layout checks**: integrated `dace-relayout` index-map equivalence into `alloy.isa ask` (`--<arg>-layout`).
- **Tile backends**: unified entry point `alloy.tilelower.lower(sdfg, target)` for SoftHier and Tensix; multi-output
  and row-packed Tensix tiles; Tensix row/col reductions; saturating Tensix SFPI `exp` rung; NumPy NaN propagation for
  SoftHier `min`/`max`.

## 0.1.2 (2026-11-25)

- **RISC-V V 1.0 (`rvv`)**: added RVV rows, `rvv_vsetvl` loop schedule, `llvm-mca` costs, and QEMU validation.
- **Shared tile front-end & gate**: unified `alloy.tilelower.front` and `alloy.gate` across SoftHier and Tensix; added
  SoftHier comparisons/`where`/`cumsum`/`exp`/`log` and Tensix comparisons/`where`/collectives (`Bcast`, `Allgather`,
  `Gather`, `Scatter`, `Alltoall`) using explicit async copy/wait/sync nodes.

## 0.1.1 (2026-11-24)

- Fixed profile mode stability: include manifest `config` entries in timing draws, compare outputs via in-place BLAKE2b
  digests, and fall back gracefully to the plain program if timing fails.

## 0.1.0 (2026-11-23)

Initial PyPI release (`dace-alloy`, imported as `alloy`): per-scope speculative and profile code generation
(`alloy.api.generate`), DaCe `alloy-speculative` build plugin (CPU and GPU), cross-ISA lookup (`python -m alloy.isa`),
SoftHier and Tensix tile lowering, canonical C-to-NumPy frontend, and HPCAgent-Bench plugin.
