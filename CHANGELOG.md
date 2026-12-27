<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## Unreleased

- **DaCe is an extra** *(breaking)*: install `dace-alloy[dace-extended]` (every feature) or `dace-alloy[dace]` (spcl's
  DaCe: the ISA lookup and the C frontend). The other features name the extra they need.
- **Errors in place of silent defaults** *(breaking)*: the tile backends refuse node properties they do not compute
  (`alpha`, `beta`, transposes, a reduction's start value, scan segments, communicators) and, on Tensix, a computation
  beside a matrix product or collective and a root other than 0. SoftHier programs check their inputs by name, shape and
  type. Speculative mode raises `Unverifiable` when it has no inputs to verify on: without a manifest
  the DaCe build plugin needs the `bench` extra, and it refuses a program whose inputs have a domain (`sqrt`, `log`).
  A GPU SDFG refuses CPU sweep arguments. A crash of Alloy's timing fails the bench episode.
- **Removed environment variables** *(breaking)*: `ALLOY_BUDGET_SCALE`, `ALLOY_RESUME_DIR`, `ALLOY_MEMORY_DEVICES` and
  `ALLOY_SLEEF_PREFIX`. `api.generate` still resumes in an `out` folder used before.
- **Shared tile gate**: the programs both tile backends are tested on moved to `alloy/gate/`.
- **Evals**: `evals/run.sh SKILL` grades a skill page on its cases.
- **Tile backends**: SoftHier reads its architecture from `softhier.toml` and registers its expansions through one
  function. Tensix generates one and several outputs on one path, and takes the tt-metal version explicitly.
- **dace-extended 1.2.0**: SoftHier keeps a block's copy as one 2D DMA, which the 1.2.0 vectorizer would split into
  rows, and an array shorter than one tile is refused by name.
- **hpcagent-bench 1.2.1** *(breaking)*: the plugin declares plugin API 2, which older bench releases refuse.
- **Verification**: a child that ended well no longer counts as crashed when two threads ask for its exit status (exit
  code 255). Speculative mode runs all its picks together in one program and falls back to the defaults if that fails,
  and the report says why. A resumed sweep compiles again when a compiler was replaced in place.
- **Linking**: a scope's private vector library (SLEEF, ArmPL) no longer takes over the calls of a scope on glibc's
  libmvec, and `best/Makefile` keeps it private as the verified build does.
- **Tensix refuses** what its kernels do not compute: a computation beside the tile body, loops and branches, a part of
  an array, a sum onto the old output, element types float32 cannot hold, a collective over some of the rows or
  another rank's row, and a copy beside a matrix product or a collective. `C = A @ B` multiplies in that order whatever
  order the arrays are declared in.
- **SoftHier max and min scans** (wrong results before): the first cluster's share came out as that share's final
  maximum or minimum in every element. They also keep a NaN now.
- **SoftHier refuses** an int32 compare with a fraction and a collective between two element types. Both tile backends
  refuse a library node that accumulates into its output. The simulator check fails a result that is NaN on one side
  only, and every row was measured again.
- **Fixes**: an installed Alloy answers `python -m alloy.isa model` and builds the tt-metal pages, whose files were
  missing from the wheel. A reference run with a manifest is reported as `reference`. The plugin's
  install step leaves an Alloy installed from PyPI alone. A CUDA or HIP answer that needs a library names its path.
- **Released dependencies**: dace-extended, dace-relayout and hpcagent-bench come from PyPI, with no git pins.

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
