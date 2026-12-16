Tile Accelerator Backends
=========================

Alloy lowers specialized DaCe SDFGs to two tile accelerators: **SoftHier v1**
(``alloy/targets/softhier/lower/``, simulated on GVSoC) and **Tenstorrent Tensix**
(``alloy/targets/tensix/lower/``, simulated on ``ttsim``). Both generate verified baseline code that moves data
in program order; overlapping transfers, multicast trees, and cross-kernel on-chip residency are left to higher
levels or agents via ``alloy.isa ask``.

Shared Infrastructure
---------------------

* **Entry** (:func:`alloy.tilelower.lower`): lowers an SDFG in place for ``"softhier"`` or ``"tensix"`` and
  returns target sources.
* **Front-end** (:func:`alloy.tilelower.front`): substitutes specialized constants, expands ``numpy.where``,
  simplifies and fuses elementwise maps, and runs DaCe's ``VectorizeCPUMultiDim`` at the target tile width
  (power-of-two lanes up to 256 for SoftHier; 32x32 = 1024-element tiles for Tensix).
* **Loud refusals** (:class:`alloy.tilelower.Unsupported`): base exception for both backends; neither falls back
  silently to unmodeled scalar loops.
* **Verification gate** (:mod:`alloy.gate`): checks outputs against float64 references (exact for integer/bool)
  and verifies that planted-bug mutants fail.

Backend Comparison
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Aspect
     - SoftHier v1
     - Tenstorrent Tensix
   * - Compute engines
     - Spatz RVV loops on core 0; RedMulE for f16 GEMM
     - SFPU and FPU calls on 32x32 DST tiles
   * - Data movement
     - iDMA copies on DMA core with ``DmaWait`` + cluster ``Sync``
     - NoC reads/writes with ``NocWait`` + circular-buffer ``Sync``
   * - Work distribution
     - Round-robin cluster striping over flattened kernel iterations
     - Even tile split across cores (host sums reduction partials)
   * - Memory layout
     - Single HBM region or block/page-cyclic HBM placement
     - Interleaved DRAM pages or L1 height sharding
   * - Element types
     - ``float32``, ``float16``, ``int32``
     - ``float32``
   * - Collectives
     - ``Allreduce``, ``Reduce``, ``ReduceScatter``, ``Bcast``, ``Allgather``, ``Gather``, ``Scatter``, ``Alltoall``, ``Barrier``
     - ``Bcast`` (multicast), ``Allgather``, ``Gather``, ``Scatter``, ``Alltoall`` on whole tiles
   * - ``exp`` / ``log``
     - Scalar Spatz loop over strict Remez ladder
     - SFPU rows on ``ttsim``; card-checked SFPI rungs on tt-metal 0.6x

Refusal Rules & Known Limits
----------------------------

Both backends refuse masked tiles/copies and non-contiguous tile operands.

* **SoftHier** refuses top-level control flow around kernels, ``int32`` division or reversed subtraction,
  ``float16`` sums, non-supported unary ops, strided inner copy dims, placed-to-placed copies, and collectives
  in kernels with more iterations than clusters. Because GVSoC halts on RVV mask instructions and newlib
  transcendentals, comparisons/selects run as scalar loops and ``exp``/``log`` use range-reduced Remez kernels.
* **Tensix** refuses non-``float32`` inputs, multi-output programs in card contract v2, non-sum/max reductions,
  multi-state tile copy chains, combining collectives, live sets exceeding DST capacity, more cores than tiles,
  and unsupported placements. On tt-metal 0.6x hardware, card-checked SFPI rungs substitute for ``exp_tile`` and
  ``log_tile`` to preserve f32 accuracy.
