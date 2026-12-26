.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

SoftHier v1 Backend
===================

``alloy.targets.softhier.lower`` is a DaCe target for the SoftHier v1 many-cluster RISC-V accelerator, simulated on
GVSoC. Importing the package registers its storages, schedule, code generator and library-node expansions.

Platform
--------

* A 2D mesh of clusters. Each has Snitch cores, L1 TCDM memory, an iDMA engine, a RedMulE float16 matrix unit and a
  Spatz vector unit. HBM channels sit on the mesh edges.
* Every core runs the same program. Core 0 drives Spatz and RedMulE, the last core drives iDMA. Control flow and scalar
  code run on every core.

The architecture comes from ``[target.config]`` of ``alloy/targets/softhier/softhier.toml``, the configuration the
checked ISA rows ran on.

Lowering
--------

``passes.lower`` runs these steps:

1. :func:`alloy.tilelower.front` turns elementwise maps into tile nodes, at the widest tile that divides every extent.
2. Global arrays go to HBM, with their ``dace.placement`` checked against the HBM nodes.
3. Whole-array nodes (matrix product, reduction, scan, copy, ``Allreduce``) expand to kernels.
4. Every top-level map becomes a kernel over the clusters, its arrays in TCDM.
5. Each node in a kernel gets its implementation, or :class:`~alloy.tilelower.Unsupported` is raised.
6. A wait and a cluster barrier follow each node that drives an engine.

Code
----

.. list-table::
   :widths: 30 70

   * - ``passes.py``, ``program.py``
     - the steps above, the program folder (``write_folder``) and its results (``read_results``)
   * - ``codegen/target.py``
     - the DaCe code generator
   * - ``library/``
     - one module per engine: ``dma``, ``rvv``, ``redmule``, ``collectives``, ``sync``, and whole-array ``kernels``.
       Each registers its expansions through ``common.register``
   * - ``hbm.py``, ``arch.py``
     - array placement over the HBM nodes, and the architecture
   * - ``runtime/include/softhiergen/``
     - the C runtime. Vector instructions stay in its ``noinline`` helpers, so GCC cannot move one onto a core
       without Spatz

Testing
-------

The unit tests need no toolchain. The gate runs every program of ``alloy/gate`` on GVSoC:

.. code-block:: bash

   python -m alloy.targets.softhier.lower.gate.run prepare out/gate   # generate
   alloy/targets/softhier/lower/gate/ault.sh out/gate run1            # build and run on ault
   python -m alloy.targets.softhier.lower.gate.run check out/gate     # compare with NumPy
