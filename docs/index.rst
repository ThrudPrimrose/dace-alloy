.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

DaCe Alloy: Per-Scope Code Generation & ISA Backend
===================================================

*Speculative and profile-guided per-scope code generation for DaCe, plus an execution-checked cross-ISA reference.*

Alloy splits a DaCe SDFG into independent scopes, sweeps candidate compilers, floating-point modes, loop tails,
vector math libraries, and intrinsic renderings per scope, verifies every candidate on fuzzed inputs, selects
the best build (via timing in profile mode or roofline cost modeling in speculative mode), and links them into
a single compiled program alongside a structured report.

Alloy also provides:

* **DaCe build plugin** (``compiler.build_plugin = alloy-speculative``) for CPU and GPU SDFGs.
* **Execution-checked cross-ISA lookup** (``python -m alloy.isa``) covering x86, Arm, RISC-V, CUDA, HIP,
  Tenstorrent Tensix, and SoftHier v1.
* **Tile accelerator backends** lowering DaCe SDFGs, including tile nodes a DaCe transformation placed, to
  Tenstorrent Tensix and SoftHier v1 (:doc:`tile_backends`).
* **HPCAgent-Bench plugin and standalone MCP server** (``alloy-mcp``).

Quick start
-----------

.. code-block:: bash

   pip install dace-alloy
   # Optional extras: [bench], [mcp], [nvgpu], [amdgpu], [dev]

.. code-block:: python

   import pathlib
   from alloy import api
   from alloy.frontend import inputs
   from examples.two_scopes import two_scopes

   manifest = inputs.load(pathlib.Path("examples/two_scopes.yaml"), "examples/two_scopes.py:two_scopes")
   if __name__ == "__main__":
       result = api.generate(two_scopes.to_sdfg(), pathlib.Path("out"), manifest=manifest)

To use Alloy transparently through DaCe's ``SDFG.compile()``, set ``compiler.build_plugin = alloy-speculative``.

Lowering tile nodes
-------------------

A ``CopyLibraryNode`` and a ``TileMMA`` from a DaCe transformation, lowered on SoftHier (the SDFG is rewritten):

.. code-block:: python

   from alloy import tilelower
   unit = tilelower.lower(sdfg, "softhier")   # copy: iDMA, TileMMA: RedMulE; C++ source

and answered on a GPU (NVIDIA TMA + ``wgmma``, AMD LDS + MFMA, also Tensix, SME, AVX-512):

.. code-block:: python

   from alloy.isa.ask import Operand, Request, ask_all
   tile = Operand("shared", "f16", (64, 64), "row_major", "b128")
   ask_all([Request("sm90", "copy", {"src": Operand("global", "f16", (64, 64)), "dst": tile}),
            Request("sm90", "mma", {"a": tile, "b": tile, "c": Operand("register", "f32", (64, 64))})])

Full sample: `examples/tile_lowering.md
<https://github.com/ThrudPrimrose/dace-alloy/blob/main/examples/tile_lowering.md>`_. :doc:`tile_backends` lists what
each target takes.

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
