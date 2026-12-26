.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

DaCe Alloy: Per-Scope Code Generation & ISA Backend
===================================================

Alloy splits a DaCe SDFG into scopes, builds each scope under many compilers, flags, math libraries and intrinsic
renderings, verifies every candidate, picks the best by timing or by prediction, and links the picks into one program
with a report. It also provides:

* a **DaCe build plugin** (``compiler.build_plugin = alloy-speculative``) for CPU and GPU SDFGs,
* an execution-checked **cross-ISA lookup** (``python -m alloy.isa``, :doc:`isa`),
* **tile backends** for Tenstorrent Tensix and SoftHier v1 (:doc:`tile_backends`),
* an **HPCAgent-Bench plugin** and an **MCP server** (``alloy-mcp``).

Quick start
-----------

.. code-block:: bash

   pip install 'dace-alloy[bench]'           # everything: DaCe extended, and HPCAgent-Bench to verify with
   pip install 'dace-alloy[dace-extended]'   # tile lowering, reference builds, the ISA lookup
   pip install 'dace-alloy[dace]'            # spcl's DaCe: the ISA lookup and the C frontend

.. code-block:: python

   import pathlib
   from alloy import api
   from alloy.frontend import inputs
   from examples.two_scopes import two_scopes

   manifest = inputs.load(pathlib.Path("examples/two_scopes.yaml"), "examples/two_scopes.py:two_scopes")
   if __name__ == "__main__":
       result = api.generate(two_scopes.to_sdfg(), pathlib.Path("out"), manifest=manifest)

.. toctree::
   :caption: User Guide
   :maxdepth: 2

   design
   isa
   measurement

.. toctree::
   :caption: Tile Backends
   :maxdepth: 2

   tile_backends
   softhiergen

.. toctree::
   :caption: Reference
   :maxdepth: 2

   api
   related_work

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
