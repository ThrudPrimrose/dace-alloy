.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

DaCe Alloy
==========

Alloy generates fast code for each loop nest of a DaCe program. It builds many versions of each loop nest, checks
them, and keeps the fastest.

Alloy gives you four tools:

* a **DaCe build plugin** for CPU and GPU programs (:doc:`design`),
* an **ISA lookup** that checks its answers (:doc:`isa`),
* **tile backends** for Tenstorrent Tensix and SoftHier v1 (:doc:`tile_backends`),
* an **HPCAgent-Bench plugin** and an **MCP server** (``alloy-mcp``).

Install
-------

Pick one line:

.. code-block:: bash

   pip install 'dace-alloy[bench]'           # everything
   pip install 'dace-alloy[dace-extended]'   # tile lowering, reference builds, the ISA lookup
   pip install 'dace-alloy[dace]'            # the ISA lookup and the C frontend, on spcl's DaCe

Quick Start
-----------

Run this from the repository root:

.. code-block:: python

   import pathlib
   from alloy import api
   from alloy.frontend import inputs
   from examples.two_scopes import two_scopes

   manifest = inputs.load(pathlib.Path("examples/two_scopes.yaml"), "examples/two_scopes.py:two_scopes")
   if __name__ == "__main__":  # worker processes import this file again
       result = api.generate(two_scopes.to_sdfg(), pathlib.Path("out"), manifest=manifest)

Read ``out/report.md`` first. ``out/best/`` holds the sources and a ``Makefile``.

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
