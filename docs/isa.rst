.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

ISA Lookup (``alloy.isa``)
==========================

:mod:`alloy.isa` tells you which instruction performs an operation. It gives you code, its cost and its error. It also
tells you who checked the answer.

Use it from the shell with ``python -m alloy.isa``. Agents use it as the ``alloy_isa`` tool.

First Queries
-------------

Ask for one operation:

.. code-block:: text

   $ python -m alloy.isa lookup avx512 add f64
   avx512/f64/add: v[j] = a[j] + b[j]  (8 lanes)
     intrinsic: _mm512_add_pd(a, b) -> v
     masked:    _mm512_mask_add_pd(src, k, a, b)
     mnemonic:  vaddpd
     cost:      znver4 (llvm-mca): vaddpd %zmm15, %zmm0, %zmm0: latency 3, 1 cycles each in a stream, 1 uop(s)
   verified: compiled kernel; ...

Ask for an operation on whole arrays:

.. code-block:: text

   $ python -m alloy.isa ask avx512 add --a vector:f32:96 --b vector:f32:96
   avx512 add: feasible on vector; check: run compiled kernel
     6 x vector: _mm512_add_ps
     ...

Commands
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - It answers
   * - ``lookup <isa> <op> <dtype>``
     - Which intrinsic performs this operation?
   * - ``reverse <name>``
     - What does this intrinsic or mnemonic compute?
   * - ``assist <name>``
     - What does this helper instruction do, and which function does it help?
   * - ``kernel <isa> <function> <dtype>``
     - How do I compute ``sin`` or ``exp``? Set the error with ``--max-ulp`` or ``--max-abs``.
   * - ``tiers <function>``
     - Which polynomials exist, and how accurate are they?
   * - ``time <isa> <function> <dtype>``
     - Which kernel or library call is fastest on this machine?
   * - ``schedule <isa>``
     - Which loop forms does this ISA allow?
   * - ``skeleton <isa> <schedule> <dtype>``
     - How does such a loop look in C?
   * - ``tile <target> gemm <m> <n> <k>``
     - How do I multiply matrix tiles?
   * - ``ask <target> <op> ...``
     - How do I run this operation on arrays of this shape?
   * - ``ask-all <target> ...``
     - How do several operations work together in one kernel?
   * - ``limits <target>``
     - How much on-chip memory can I use?
   * - ``validate [<isa> <op> <dtype>]``
     - Do the table entries still hold on this machine?
   * - ``model``, ``host``, ``ops``, ``isas``
     - What does Alloy know, and what can this machine run?

Targets
-------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Target
     - Coverage
   * - CPU vectors
     - AVX2, AVX-512, NEON, SVE and RVV. The table holds memory, arithmetic, mask, reduction and scan operations.
   * - Arm SME
     - Matrix tiles in ``ZA``.
   * - CUDA and HIP
     - Math and memory calls of one thread, calls across a warp, and matrix tiles. The answer shows where the two
       dialects differ.
   * - Tensix
     - Tile operations on the FPU and SFPU. The answer names the math fidelity and the tt-metal version.
   * - SoftHier v1
     - Vector operations, iDMA transfers, the float16 matrix unit and barriers.

Math kernels come in levels. ``strict`` handles every input. ``relaxed`` needs finite inputs in a stated range. The
``mid`` levels and ``fast`` trade accuracy for speed. Each level states its measured error.

How Alloy Checks Answers
------------------------

* **CPU.** ``lookup`` compiles the code, runs it and compares the result with plain C. It uses QEMU for foreign
  instruction sets. It also searches the machine code for the expected instruction.
* **GPU, Tensix and SoftHier.** Alloy ships the results of earlier runs in ``*_verified.toml``. An edited row loses its
  old result.
* **No check possible.** The answer says ``unverified``.
* **Failed check.** Alloy prints no code.

Costs come from ``llvm-mca``. It models Zen 4 for x86, Neoverse V2 for Arm and SiFive X280 for RISC-V.

Array Queries (``ask``)
-----------------------

Describe each array as ``space:dtype:shape[:layout[:swizzle]]``. The space says where the array lives, for example
``vector``, ``global`` or ``shared``. You can also pass a ``dace-relayout`` layout as JSON.

``ask`` supports loads, stores, copies, elementwise operations, math functions, reductions, scans and ``mma``. It
returns the number of blocks, the instructions and the setup.

``ask`` refuses a shape that does not fit the target's block. It then names the nearest shapes that fit. It also names
the usual fix: a mask, a scalar loop or padding.

Maintaining Tables
------------------

Follow these steps after you change a table:

1. Run ``python -m alloy.isa validate`` and ``pytest tests/test_isa*.py``.
2. Run ``python helpers/isacost.py`` to update the costs.
3. Run ``python helpers/mathfit.py`` if you changed a math kernel.
4. Run ``python -m alloy.isa.render`` to update the skill pages. A test compares them with the tables.
5. Run ``python -m alloy.targets.<target>.isa verify`` for a GPU, Tensix or SoftHier row.
