.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Architecture & Design
=====================

Each outlined scope is compiled across a matrix of configurations, verified against a reference build, ranked by
measurement (profile mode) or by a roofline model (speculative mode), and linked into one program.

Entry Points
------------

1. **Python** (:func:`alloy.api.generate`): modes ``profile``, ``speculative`` and ``reference``.
2. **DaCe build plugin** (:mod:`alloy.dace_backend`): ``SDFG.compile()`` with ``compiler.build_plugin`` set to
   ``alloy-speculative`` returns a normal ``CompiledSDFG``. An unchanged program reuses its build. Without a
   manifest, the inputs to verify on are drawn from the SDFG, which needs the ``bench`` extra. A program whose inputs
   have a domain raises :class:`~alloy.api.Unverifiable`.
3. **HPCAgent-Bench plugin and MCP server** (``alloy/hb_plugin``, :mod:`alloy.mcpserver`): the modes and the ISA
   lookup as tools.
4. **Tile backends** (:doc:`tile_backends`): a separate path that lowers tile SDFGs to accelerators.

CPU Sweep Axes
--------------

All CPU compilers, flags, and options live in ``alloy/configuration_matrix.toml`` (validated by
:mod:`alloy.configuration_matrix`). Candidates are swept one factor at a time in staged passes:

* **Languages & compilers**: C23 and C++20 across available compilers on ``PATH`` (``gcc``, ``clang``, ``icx``,
  ``nvc``), linked against LLVM ``libomp`` so objects from different compilers share one OpenMP thread pool.
* **Floating-point levels**: ``strict``, ``contract`` (FMA), ``reciprocal``, ``noerrno``, ``reassoc``
  (reductions/scans only), and ``fast`` (finite inputs only). ``-ffast-math`` is kept per-TU and never passed on
  the link line (avoiding ``crtfastmath.o`` global FTZ/DAZ).
* **Threading**: OpenMP default plus a ``serial`` variant (``-fopenmp-simd``) for small workloads.
* **Loop tails**: ``scalar_remainder``, ``masked_remainder``, ``full_mask`` (on masked ISAs such as AVX-512 and
  SVE), and explicit ``sve_intrinsics`` via DaCe's SVE vectorizer.
* **Vector math libraries & approximations**: ``libmvec``, SVML, and SLEEF/ArmPL (privatized via ``ld -r`` so
  scopes can mix vector libraries without ``_ZGV*`` symbol collisions), plus scalar Remez approximation rungs
  gated by interval-arithmetic range proofs (:mod:`alloy.heuristics.ranges`).
* **Intrinsic tasklets**: rewrites admitted innermost elementwise or reduction loops into explicit checked SIMD
  tasklets from ``alloy/isa/intrinsics.toml`` (:mod:`alloy.backend.intrinsics`).
* **Staged pruning**: drops candidates that cannot alter generated code (e.g., tails/ISAs when no baseline loop
  vectorized, FP levels without matching operations, duplicate object files) and records every prune reason in
  the report (:mod:`alloy.heuristics.prune`).

GPU Sweep Axes
--------------

:mod:`alloy.gpu` and :mod:`alloy.gpu_build` speculate and tune CUDA (``nvcc``) and HIP (``hipcc``) device maps:

* Sweeps 1-D and 2-D thread-block shapes and optional intrinsic device-map renderings.
* Ranks candidates compile-only by zero spills, occupancy / waves-per-SIMD, warp-aligned innermost extent, and
  register pressure.
* Profile mode runs per-map coordinate descent (:func:`~alloy.gpu.descend`) on top of speculative picks.

Verification
------------

Every CPU candidate is linked into the full program (keeping other scopes at reference builds) and executed in
an isolated fork-server child on fuzzed draws (:mod:`alloy.evaluate.verify`):

* **Exact vs. band**: ``strict`` requires bit-exact output (unless the reference itself varies across OpenMP
  team sizes/runs due to parallel reductions). Relaxed levels grade under HPCAgent-Bench's ``compare_arrays``
  band plus the SDFG-derived accumulation floor :math:`\varepsilon_{\mathrm{acc}} \sqrt{l} \|y\|_\infty`.
* **Race detection**: repeated calls and multiple OpenMP team sizes probe for lost updates in reductions.

Timing & Speculative Mode
-------------------------

* **Profile mode** (:mod:`alloy.evaluate.timing`): wraps each scope entry with ``-Wl,--wrap`` timing hooks,
  sizes working sets beyond the largest host cache, pins one thread per physical core, screens candidates in
  resumable chunks, re-times top candidates on all physical cores, and requires non-overlapping confidence
  intervals to beat the reference (:doc:`measurement`).
* **Speculative mode** (:mod:`alloy.heuristics.predict`): estimates cycles per element from disassembly loops,
  ``llvm-mca`` throughput/latency, measured sustained memory bandwidth, and OpenMP region overhead (when running
  sizes are known), plus register-pressure-driven map fission (:mod:`alloy.heuristics.fission`). Replaces the
  default only when the predicted gain exceeds ``timing.speculative_margin``. The picks then run together in one
  program, and every scope keeps its default if that program fails verification.

Report Format
-------------

:mod:`alloy.report` emits a schema-validated ``report.json`` and renders ``report.md`` containing:

1. Host vectorization matrix (ISA x loop tail support).
2. Outlined program control-flow tree (:mod:`alloy.frontend.tree`).
3. Per-scope traits, candidate drop/prune reasons, and top-k ranked variants.
4. Whole-program verdict matrix, selected compile/link commands (``best/Makefile``), and hand-optimization
   guidance (:mod:`alloy.guidance`) for scopes left unvectorized or calling ``libm``.
