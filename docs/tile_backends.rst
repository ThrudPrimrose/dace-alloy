.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Tile Backends
=============

Alloy lowers DaCe programs to two tile accelerators:

* **SoftHier v1** runs on the GVSoC simulator (:doc:`softhiergen`).
* **Tenstorrent Tensix** runs on the ``ttsim`` simulator.

One call does the work:

.. code-block:: python

   from alloy import tilelower

   unit = tilelower.lower(sdfg, "softhier")           # C++ source, as a string
   prog = tilelower.lower(sdfg, "tensix", scalars)    # a Program: reader, compute and writer kernels

The call changes the SDFG. It also fixes every size symbol. Alloy raises :class:`alloy.tilelower.Unsupported` with the
reason when it cannot lower something.

Alloy moves data in program order. It does not overlap transfers. It does not keep data on the chip between kernels.

Lower a NumPy Program
---------------------

Both backends accept the SDFG of a plain ``@dace.program``. :func:`alloy.tilelower.front` prepares it:

1. It fills in the sizes.
2. It fuses elementwise maps.
3. It cuts the maps into tiles. SoftHier uses vectors of up to 256 values. Tensix uses 32 x 32 tiles.

Some nodes work on whole arrays. SoftHier turns a matrix product, reduction, scan, copy or ``Allreduce`` into a kernel.
Tensix accepts one matrix product or one collective per program.

Lower Your Own Tile Nodes
-------------------------

SoftHier also lowers tile nodes that your own transformation placed. Tensix does not. Follow these rules:

* **Kernels.** Make each top-level map one kernel. Its iterations go round-robin over the clusters. Place only access
  nodes outside the kernels. Put the states in one straight sequence.
* **Memory.** Leave the storages alone. Alloy puts global arrays in HBM and a kernel's arrays in TCDM.
* **Copies.** Connect HBM and TCDM with a ``CopyLibraryNode``. Alloy turns it into an iDMA transfer. Tile nodes read
  only TCDM, and each tile must be contiguous.
* **Matrix products.** Use ``TileMMA`` with float16. Pass the same tile as ``_cin`` and ``_c``. RedMulE runs it.
* **Other operations.** Use ``TileBinop``, ``TileUnop``, ``TileFMA``, ``TileITE``, ``TileReduce``, ``TileScan``, or a
  constant ``TileGather`` as a fill. Spatz runs them.
* **Loops.** Use a nested map with ``ScheduleType.Sequential`` for a loop inside a kernel.
* **Synchronization.** Add nothing. Alloy waits for each engine and adds the barriers.
* **Collectives.** Alloy also lowers ``Sync`` and ``dace.libraries.comm``. A collective needs a kernel with one
  iteration per cluster. So does a grid-wide ``Sync``.

`The tile walk-through <https://github.com/ThrudPrimrose/dace-alloy/blob/main/examples/tile_lowering.md>`_ builds and
runs a blocked matrix product this way. It also covers GPUs and CPUs. There Alloy answers each node with
:func:`alloy.isa.ask.ask_all` and leaves the SDFG alone.

Compare the Backends
--------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - SoftHier v1
     - Tensix
   * - Input
     - a NumPy program or placed tile nodes
     - a NumPy program
   * - Compute
     - Spatz, and RedMulE for float16 products
     - SFPU and FPU on 32 x 32 tiles
   * - Data movement
     - iDMA, then a wait and a barrier
     - NoC reads and writes through circular buffers
   * - Work split
     - iterations go round-robin over clusters, a product splits into 2D blocks
     - tiles split evenly over cores, the host combines partial reductions
   * - Memory layout
     - one HBM region, or blocks and pages spread over HBM nodes
     - interleaved DRAM pages, or L1 height shards
   * - Types
     - ``float32``, ``float16``, ``int32``
     - ``float32``, and ``float16`` for a product
   * - Collectives
     - ``Allreduce``, ``Reduce``, ``ReduceScatter``, ``Bcast``, ``Allgather``, ``Gather``, ``Scatter``, ``Alltoall``,
       ``Barrier``
     - ``Bcast``, ``Allgather``, ``Gather``, ``Scatter``, ``Alltoall`` on whole tiles
   * - ``exp`` and ``log``
     - a scalar loop with a ``strict`` polynomial
     - SFPU calls, or SFPI kernels on tt-metal 0.6x

What Alloy Refuses
------------------

**Both backends** refuse:

* masked tiles, and tiles that are not contiguous,
* a tile width that does not divide an extent,
* a library node that adds to its old output,
* ``alpha``, ``beta`` or a transpose on a matrix product,
* a reduction with a start value,
* nonblocking collectives and sub-communicators.

**SoftHier** also refuses:

* loops and branches around kernels,
* ``float16`` sums and ``int32`` division,
* an ``int32`` compare with a fraction,
* a collective between two element types,
* a collective in a kernel with more iterations than clusters.

**Tensix** also refuses:

* loops and branches,
* any other computation or copy beside the tile body, the product or the collective,
* a tile body that covers part of an array,
* a sum onto the old output,
* reductions other than sum and max,
* collectives that combine data, skip rows or use a root other than 0,
* more live tiles than the DST registers hold,
* other element types.

:mod:`alloy.targets.tensix.lower.admission` holds the Tensix checks.
