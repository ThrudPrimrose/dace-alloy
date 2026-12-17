.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

SoftHier v1 Backend (``softhiergen``)
=====================================

``alloy.targets.softhier.lower`` is a self-contained DaCe target plugin for the SoftHier v1 many-cluster RISC-V
accelerator (GVSoC ``pulp.chips.soft_hier_old.flex_cluster``). Importing the package registers SoftHier memory
storages, execution schedule, code generator, and library-node expansions without modifying DaCe.

Platform Model
--------------

* **Cluster mesh**: 2D grid of clusters, each containing Snitch cores, shared L1 TCDM SRAM, an iDMA engine, a
  RedMulE f16 matrix accelerator, and optional Spatz RVV vector units.
* **Memory map**: per-cluster instruction/BSS memory (L3), shared side HBM channels along mesh edges (west,
  north, east, south; 64-bit DMA addresses), and optional per-cluster stacked DRAM.
* **Core roles**: all cores run the same ELF; control flow and scalar tasklets replicate across cores, while
  core 0 drives Spatz/RedMulE and the last core drives iDMA.
* **Synchronization**: ``flex_intra_cluster_sync()`` synchronizes within a cluster; ``flex_global_barrier_xy()``
  synchronizes all clusters. Spatz vector stores are drained with a scalar load fence because ``fence`` only
  drains the scalar LSU in the simulator model.

Package Structure
-----------------

* ``arch.py`` / ``storage.py`` / ``hbm.py``: platform configuration (``Arch``, ``V1``), ``SoftHier_HBM`` /
  ``SoftHier_TCDM`` / ``SoftHier_Device``, and multi-node HBM placement validation and section mapping.
* ``passes.py`` / ``program.py``: lowering pipeline (:func:`lower`), C++ unit emission (``generate``), runnable
  folder assembly (``write_folder``), and simulator output parsing (``read_results``).
* ``codegen/target.py``: ``SoftHierCodeGen`` emitting standalone C++ kernels and HBM share tables.
* ``library/``: expansions for whole-array kernels (``kernels.py``), iDMA transfers (``dma.py``), Spatz RVV tile
  ops (``rvv.py``), RedMulE MMA (``redmule.py``), cluster collectives (``collectives.py``), and waits/barriers
  (``sync.py``).
* ``runtime/include/softhiergen/``: standalone headers (``dsh.h``, ``dsh_math.h``, ``dsh_rt.h/c``, ``dsh_rvv.h``)
  replacing ``<dace/dace.h>``. All RVV instructions live inside ``noinline`` ``dsh_rvv_*`` helpers so GCC never
  hoists vector instructions past core-role guards.

Lowering Pipeline
-----------------

``passes.lower(sdfg, tile=256)`` executes in order:

1. Run :func:`alloy.tilelower.front` at the widest power-of-two tile dividing all elementwise extents.
2. Assign global arrays to ``SoftHier_HBM`` and validate any ``dace.placement.Placement`` against HBM node
   capacities.
3. Convert access-to-access edges to ``CopyLibraryNode`` and expand top-level whole-array library nodes
   (``MatMul``, ``Gemm``, ``Reduce``, ``CopyLibraryNode``, ``Allreduce``) into per-cluster kernels.
4. Assign remaining top-level maps to ``SoftHier_Device`` (with TCDM array transients and register scalars).
5. Enforce top-level straight-line kernel structure and ensure placed arrays are touched only by iDMA copies.
6. Select SoftHier implementations for all in-kernel library nodes (refusing unsupported nodes with
   ``LoweringError``).
7. Insert engine waits (``DmaWait``, ``RedmuleWait``) and cluster barriers after role-guarded nodes.
8. Expand all library nodes recursively.

Library Node Lowering
---------------------

* **Copies** (``SoftHierDMA``): 1D/2D contiguous or row-strided transfers via ``dsh_dma_1d`` / ``dsh_dma_2d``.
  Single-node placed slices transfer directly from the node share; cross-block placed slices loop over
  contiguous runs.
* **Tile ops** (``SoftHierRVV``): elementwise arithmetic, FMA, scan, reductions, and unary ops on Spatz
  (preserving NumPy NaN propagation for ``min``/``max``).
* **Matrix multiply** (``SoftHierRedMulE``): in-place f16 ``TileMMA`` on RedMulE (zeroing ``C`` via Spatz when
  ``beta = 0``).
* **Collectives**: iDMA pushes between global barriers across clusters (all-to-all serialized per sender turn to
  avoid v1 simulator deadlock).

Testing
-------

* Unit tests run without the RISC-V toolchain via ``pytest -m "not softhier"`` (including host-compiled iDMA
  placement tests).
* Full compilation and GVSoC simulator checks run under the ``softhier`` marker and the simulator gate
  (``alloy.targets.softhier.lower.gate.run``).
