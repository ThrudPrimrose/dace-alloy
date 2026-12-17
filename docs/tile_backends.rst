.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Tile Accelerator Backends
=========================

Alloy lowers specialized DaCe SDFGs to two tile accelerators: **SoftHier v1** (``alloy/targets/softhier/lower/``,
simulated on GVSoC) and **Tenstorrent Tensix** (``alloy/targets/tensix/lower/``, simulated on ``ttsim``). Both emit
baseline code that moves data in program order. Overlapped transfers, multicast, and on-chip residency across
kernels are left to the caller.

One call lowers an SDFG in place, with every size symbol specialized:

.. code-block:: python

   from alloy import tilelower

   unit = tilelower.lower(sdfg, "softhier")   # the C++ unit (str)
   prog = tilelower.lower(sdfg, "tensix")     # a Program: reader, compute and writer kernels

A program or node a backend cannot lower raises :class:`alloy.tilelower.Unsupported` with the reason. Neither
backend falls back to scalar loops it does not model.

Lowering Tile Nodes from a DaCe Transformation
----------------------------------------------

SoftHier lowers tile nodes that a transformation placed itself. Emit this structure and call
``tilelower.lower(sdfg, "softhier")``:

* **Kernels.** Each top-level map is one kernel. Its iterations stride over the clusters (iteration ``it`` runs on
  cluster ``it % clusters``). Outside kernels, the top level holds only access nodes, in a straight sequence of
  states.
* **Memory.** Alloy sets the storages: global arrays to HBM, transients inside a kernel to the cluster's TCDM
  (scalars to registers).
* **Data movement.** A ``CopyLibraryNode`` between an HBM subset and a TCDM tile becomes an iDMA transfer (1D or
  row-strided 2D). Tile nodes read only TCDM tiles, each one contiguous run.
* **Compute.** ``TileMMA`` (float16) runs on RedMulE, ``_cin`` and ``_c`` the same tile. ``TileBinop``,
  ``TileUnop``, ``TileFMA``, ``TileITE``, ``TileReduce``, ``TileScan`` and a constant ``TileGather`` (a fill) run on
  Spatz.
* **Loops.** A nested map with ``ScheduleType.Sequential`` inside a kernel becomes a plain loop (a K loop).
* **Synchronization.** Alloy adds the engine wait and a cluster barrier after every iDMA, RedMulE and Spatz node.
  ``Sync`` and the ``dace.libraries.comm`` collectives lower too. A collective or grid-scope ``Sync`` needs a kernel
  of one iteration per cluster.

`examples/blocked_gemm.py <https://github.com/ThrudPrimrose/dace-alloy/blob/main/examples/blocked_gemm.py>`_
builds a 2D-blocked float16 GEMM this way: a map over C's blocks, a zeroed C tile, a sequential K loop of two copies
and one ``TileMMA``, then one copy back. Each cluster reads its panels from HBM, so no data crosses the NoC between
clusters.

.. code-block:: bash

   python examples/blocked_gemm.py                  # print the generated C++ unit
   python examples/blocked_gemm.py out/gemm         # write a GVSoC program folder
   out/gemm/build_run.sh                            # build and simulate (SoftHier SDK, GVSoC)
   python examples/blocked_gemm.py out/gemm check   # compare C with A @ B

Tensix takes no placed tile nodes. It lowers a whole NumPy program (see below).

Tile Nodes on GPUs and Other Targets
------------------------------------

On NVIDIA ``sm90``, AMD ``gfx942`` and ``gfx90a``, Tensix, SME and the CPU vector ISAs, Alloy answers each tile node
instead of rewriting the SDFG. A node becomes an :class:`alloy.isa.ask.Request` (its memlets give the element type
and tile shape, the caller gives the memory space, layout and swizzle), and :func:`alloy.isa.ask.ask_all` returns
the instructions, host setup, code to paste, and how that code was checked:

* **sm90.** A copy into a 128B-swizzled shared tile is a TMA load (``cp.async.bulk.tensor.2d`` completed through an
  mbarrier). ``TileMMA`` is ``wgmma.mma_async`` per warpgroup with an f32 accumulator.
* **gfx942, gfx90a.** A copy is ``global_load_dwordx4`` plus an XOR-swizzled ``ds_write_b128`` into LDS.
  ``TileMMA`` is ``v_mfma_f32_32x32x8`` per wave64.
* **Tensix.** ``matmul_tiles`` per 32 x 32 tile, its inputs read through circular buffers.

`examples/tile_isa.py <https://github.com/ThrudPrimrose/dace-alloy/blob/main/examples/tile_isa.py>`_ builds the
requests from ``blocked_gemm.py``'s memlets. `examples/tile_lowering.md
<https://github.com/ThrudPrimrose/dace-alloy/blob/main/examples/tile_lowering.md>`_ walks through every target.

Lowering a NumPy Program
------------------------

Both backends lower an SDFG straight from a ``@dace.program``. :func:`alloy.tilelower.front` first substitutes the
specialized sizes, expands ``numpy.where``, fuses elementwise maps, and runs DaCe's ``VectorizeCPUMultiDim`` at the
target tile width (power-of-two lanes up to 256 on SoftHier, 32 x 32 tiles on Tensix). Whole-array nodes the
vectorizer leaves become backend kernels: on SoftHier a matrix product, reduction, scan, copy, or ``Allreduce``; on
Tensix one matrix product or one collective.

Backend Comparison
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Aspect
     - SoftHier v1
     - Tenstorrent Tensix
   * - Input
     - NumPy program, or placed tile nodes
     - NumPy program: elementwise maps, one matrix product, or one collective
   * - Compute engines
     - Spatz RVV on core 0; RedMulE for float16 matrix products
     - SFPU and FPU on 32 x 32 DST tiles
   * - Data movement
     - iDMA on the DMA core, then a wait and a cluster barrier
     - NoC reads and writes, circular-buffer handoff
   * - Work distribution
     - Kernel iterations striped over clusters; a matrix product in 2D blocks over the cluster grid
     - Tiles split evenly over cores (the host sums reduction partials)
   * - Memory layout
     - One HBM region, or block/page-cyclic placement over HBM nodes
     - Interleaved DRAM pages, or L1 height sharding
   * - Element types
     - ``float32``, ``float16``, ``int32``
     - ``float32``
   * - Collectives
     - ``Allreduce``, ``Reduce``, ``ReduceScatter``, ``Bcast``, ``Allgather``, ``Gather``, ``Scatter``,
       ``Alltoall``, ``Barrier``
     - ``Bcast`` (multicast), ``Allgather``, ``Gather``, ``Scatter``, ``Alltoall`` on whole tiles
   * - ``exp`` / ``log``
     - Scalar Spatz loop over a strict Remez ladder
     - SFPU rows on ``ttsim``; card-checked SFPI rungs on tt-metal 0.6x

Refusals
--------

Both backends refuse masked tiles and non-contiguous tile operands: the tile width must divide every elementwise
extent.

* **SoftHier** also refuses control flow around kernels, ``int32`` division and reversed subtraction, ``float16`` sums, unary ops without a
  Spatz loop, strided copies inside a row, copies between placed arrays, and collectives in kernels with more
  iterations than clusters.
* **Tensix** also refuses non-``float32`` inputs, reductions other than sum and max, combining collectives, live
  sets larger than DST, more cores than tiles, and matrix products with ``N != K``.
