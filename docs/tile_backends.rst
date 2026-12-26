.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Tile Accelerator Backends
=========================

Alloy lowers DaCe SDFGs to **SoftHier v1** (simulated on GVSoC) and **Tenstorrent Tensix** (simulated on ``ttsim``).
One call lowers an SDFG in place, with every size symbol specialized:

.. code-block:: python

   from alloy import tilelower

   unit = tilelower.lower(sdfg, "softhier")           # the C++ unit (str)
   prog = tilelower.lower(sdfg, "tensix", scalars)    # a Program: reader, compute and writer kernels

A program, node or node property that a backend does not compute raises :class:`alloy.tilelower.Unsupported` with the
reason. The code moves data in program order: overlapped transfers and data kept on chip between kernels are left to
the caller.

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

`examples/tile_lowering.md
<https://github.com/ThrudPrimrose/dace-alloy/blob/main/examples/tile_lowering.md>`_ lowers a blocked GEMM this way and
runs it. Tensix takes no placed tile nodes, only a whole NumPy program.

On GPUs, SME and the CPU vector ISAs, Alloy answers each tile node instead of rewriting the SDFG
(:func:`alloy.isa.ask.ask_all`, the same page).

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

Both backends refuse masked tiles, a library node that accumulates into its output, tile operands that are not one
contiguous run, a tile width that does not divide an extent, ``alpha``, ``beta`` and transposes of a matrix product,
reductions with a start value, and nonblocking or sub-communicator collectives.

* **SoftHier** also refuses control flow around kernels, ``float16`` sums, ``int32`` division, and collectives in
  kernels with more iterations than clusters.
* **Tensix** also refuses control flow, a computation beside the tile body, a tile body over part of an array, a sum
  onto the output's old value, reductions other than sum and max, collectives that combine data, run over some of
  the rows or have a root other than 0, more live tiles than DST holds, and element types other than
  ``float32`` (a matrix product also takes ``float16``).
  :mod:`alloy.targets.tensix.lower.admission` holds these checks.
