.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

API Reference
=============

Core Entry Points
-----------------

.. automodule:: alloy.api
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alloy.dace_backend
   :members:
   :undoc-members:
   :show-inheritance:

Configuration & Reporting
-------------------------

.. automodule:: alloy.configuration_matrix
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: Field

.. automodule:: alloy.report
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alloy.guidance
   :members:
   :undoc-members:
   :show-inheritance:

GPU & Machine Discovery
-----------------------

.. automodule:: alloy.gpu
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alloy.gpu_build
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alloy.machine
   :members:
   :undoc-members:
   :show-inheritance:

Tile Backends
-------------

.. automodule:: alloy.tilelower
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alloy.targets.softhier.lower.program
   :members: generate, write_folder, read_results

.. automodule:: alloy.isa.ask
   :members: Operand, Request, Feasible, Combined, Infeasible, ask, ask_all
