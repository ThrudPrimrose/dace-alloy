.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

SoftHier v1 Backend
===================

``alloy.targets.softhier.lower`` generates C++ for the SoftHier v1 accelerator. The GVSoC simulator runs the result.
:doc:`tile_backends` explains how to call the backend. This page explains how it works.

The Machine
-----------

* SoftHier has a 2D mesh of clusters. HBM channels sit on the edges.
* Each cluster has cores, a local memory (TCDM), a DMA engine (iDMA), a vector unit (Spatz) and a float16 matrix unit
  (RedMulE).
* Every core runs the same program. Core 0 drives Spatz and RedMulE. The last core drives iDMA.

``[target.config]`` in ``alloy/targets/softhier/softhier.toml`` sets the sizes. The checked ISA rows ran on this
configuration.

The Steps
---------

``passes.lower`` performs six steps:

1. :func:`alloy.tilelower.front` turns elementwise maps into tile nodes. It picks the widest tile that divides every
   extent.
2. The backend puts global arrays in HBM and checks their ``dace.placement``.
3. It expands nodes that work on whole arrays into kernels. These are matrix products, reductions, scans, copies and
   ``Allreduce``.
4. It turns every top-level map into a kernel over the clusters. The kernel's arrays go to TCDM.
5. It picks an implementation for each node. It raises :class:`~alloy.tilelower.Unsupported` when none fits.
6. It adds a wait and a cluster barrier after each node that drives an engine.

The Code
--------

.. list-table::
   :widths: 35 65

   * - ``passes.py``
     - runs the steps above
   * - ``program.py``
     - writes the program folder (``write_folder``) and reads the results (``read_results``)
   * - ``codegen/target.py``
     - is the DaCe code generator
   * - ``library/``
     - holds one module per engine. Each module registers its expansions through ``common.register``
   * - ``hbm.py``
     - places arrays on the HBM nodes
   * - ``arch.py``
     - describes the architecture
   * - ``runtime/include/softhiergen/``
     - is the C runtime. It keeps vector instructions in ``noinline`` helpers. GCC could otherwise move one onto a core
       without Spatz

Testing
-------

The unit tests need no toolchain. The gate runs every program of ``alloy/gate`` on GVSoC. It has three steps:

.. code-block:: bash

   gate=alloy/targets/softhier/lower/gate
   python -m alloy.targets.softhier.lower.gate.run prepare out/gate                     # clear each case, generate it
   $gate/slurm.sh out/gate my-cluster /scratch/me/gate /scratch/me/softhier-v1.sif      # build and run them
   python -m alloy.targets.softhier.lower.gate.run check out/gate                       # compare with NumPy

``slurm.sh`` passes further arguments to ``sbatch``, for example ``-A account -p partition``.
``helpers/build_softhier_image.sh`` builds the image.
