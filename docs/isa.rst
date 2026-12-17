.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Cross-ISA Lookup (``alloy.isa``)
================================

:mod:`alloy.isa` is an execution-checked reference for writing low-level vector, GPU, and tile code. It maps
abstract mathematical operations to target-specific intrinsics, math kernels, costs, loop skeletons, and
logical-data lowering plans via ``python -m alloy.isa`` (or the ``alloy_isa`` MCP/bench tool).

Supported Targets
-----------------

* **CPU SIMD** (``alloy/isa/intrinsics.toml``): abstract ops (:mod:`alloy.isa.ops` — loads/stores, gather/scatter,
  arithmetic, FMA, sqrt, comparisons, select, bitwise/shifts, reductions, prefix scans, mask generation, and math
  functions) across **AVX2**, **AVX-512**, **NEON**, **SVE**, and **RVV**, plus hardware assists and
  compile-verified loop schedule skeletons.
* **Math kernels** (``alloy/isa/mathkernels.toml``): minimax (Remez) polynomial ladders (``strict``, ``relaxed``,
  ``mid*``, ``fast``) for transcendental math functions, selectable by ``--max-ulp`` or ``--max-abs``, plus
  scalar C renderings for compiler auto-vectorization and reference Taylor/Chebyshev tiers.
* **Instruction costs** (``alloy/isa/costs.toml``): ``llvm-mca`` uops, latency, and reciprocal throughput
  (modelled on Zen 4 for x86 and Neoverse V2 for Arm, exposing microarchitectural effects such as double-pumped
  512-bit execution).
* **CUDA & HIP** (``alloy/targets/simt/``): per-thread math/memory intrinsics and warp/wavefront collectives
  highlighting dialect differences (32-lane masked ``__shfl_down_sync`` vs. 64-lane unmasked ``__shfl_down``),
  plus GPU matrix tile kernels (Hopper ``wgmma`` and CDNA2/CDNA3 ``mfma`` across f16, bf16, and FP8 OCP/FNUZ).
* **Arm SME** (``alloy_tile_sme.h``): streaming outer-product ``ZA`` tile kernels with ``svwhilelt`` predication.
* **Tenstorrent Tensix** (``alloy/targets/tensix/``): 32x32 DST-tile FPU/SFPU operations, math-fidelity rules
  (``HiFi2``/``HiFi3``), tt-metal 0.6x/0.8x API differences, and card-checked SFPI ``exp``/``log`` rungs.
* **SoftHier v1** (``alloy/targets/softhier/``): Spatz RVV arithmetic/reductions, iDMA 1D/2D/remote transfers,
  RedMulE f16 MMA, and cluster/global barriers verified on GVSoC.

Execution Verification
----------------------

``lookup`` compiles and runs each candidate intrinsic or recipe on test lanes against a scalar reference (natively
or under QEMU when available) and checks disassembly for the expected mnemonic. Rows that cannot execute on the
host are clearly labelled ``unverified``; failed checks emit no spelling to stdout. GPU, Tensix, and SoftHier
verdicts are recorded in ``*_verified.toml`` tables.

CLI Commands
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Command
     - Description
   * - ``lookup <isa> <op> <dtype>``
     - Return verified intrinsic/recipe, ``llvm-mca`` cost, and check status (``--json`` for structured output)
   * - ``reverse <name>``
     - Explain what an intrinsic, mnemonic, or SDK/API symbol computes
   * - ``assist <name>``
     - Explain a target hardware assist instruction
   * - ``kernel <isa> <fn> <dtype>``
     - Emit a precision-bounded math kernel (``--max-ulp`` / ``--max-abs``)
   * - ``tiers <fn>`` / ``time <isa> <fn> <dtype>``
     - Inspect polynomial accuracy tiers or benchmark rungs against ``libm`` / ``libmvec``
   * - ``schedule <isa>`` / ``skeleton <isa> <sched> <dtype>``
     - List valid loop schedules or emit a compiled C loop skeleton
   * - ``validate [<isa> <op> <dtype>]``
     - Execute validation checks across runnable rows
   * - ``ask <target> <op> ...`` / ``ask-all``
     - Lower a logical-data operation (``space:dtype:shape[:layout]``) into target steps or report exact shape/layout fixes
   * - ``tile`` / ``limits`` / ``model`` / ``host`` / ``ops`` / ``isas``
     - Query matrix tile kernels, on-chip memory budgets, abstract memory model, and host capabilities

Logical-Data Queries (``ask``)
------------------------------

``ask`` accepts logical operands (``space:dtype:shape[:layout[:swizzle]]``, optionally with ``dace-relayout``
JSON layouts) and lowers ``load``, ``store``, ``copy``, elementwise ops, math functions, reductions, scans, and
``mma`` into target block multiples:

.. code-block:: text

   $ python -m alloy.isa ask avx512 add --a vector:f32:96 --b vector:f32:96
   avx512 add: feasible on vector; check: run compiled kernel
     6 x vector: _mm512_add_ps
     ...

When a shape is not a multiple of the target block (register width, 32x32 tile, or 128-byte GPU K-block), ``ask``
reports the nearest feasible shapes and the target's remainder strategy (masking, scalar tail, or padding).

Maintaining Tables
------------------

1. Update ``intrinsics.toml`` (checked against compiler headers) and run ``python -m alloy.isa validate`` plus
   ``tests/test_isa*.py``.
2. Refresh derived tables with ``python helpers/isacost.py`` and ``python helpers/mathfit.py`` as needed.
3. Regenerate skill pages via ``python -m alloy.isa.render``.
4. Verify accelerator tables with ``python -m alloy.targets.<target>.isa verify``.
