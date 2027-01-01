.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Architecture & Design
=====================

This page explains how Alloy turns one SDFG into one fast, checked program.

Terms
-----

* A **scope** is one top-level loop nest. Alloy compiles each scope on its own.
* A **candidate** is one way to build a scope: a compiler, its flags, a math library and a code form.
* The **reference** is the scope's default build. Alloy checks every candidate against it.
* A **manifest** describes a program's inputs, sizes and outputs.

Entry Points
------------

Python
   :func:`alloy.api.generate` takes an SDFG and an output folder. Its mode decides how Alloy picks:

   * ``profile`` times the candidates. It needs a manifest.
   * ``speculative`` predicts the fastest candidate.
   * ``reference`` keeps the default builds.

DaCe build plugin
   :mod:`alloy.dace_backend` runs inside ``SDFG.compile()``. Set ``compiler.build_plugin`` to ``alloy-speculative``.
   The call returns a normal ``CompiledSDFG``. Alloy reuses the build of an unchanged program. It draws the test
   inputs from the SDFG, which needs the ``bench`` extra. It raises :class:`~alloy.api.Unverifiable` when an input has
   a restricted domain, as under ``sqrt`` or ``log``.

HPCAgent-Bench plugin and MCP server
   ``alloy/hb_plugin`` and :mod:`alloy.mcpserver` offer the modes and the ISA lookup as tools.

Tile backends
   :doc:`tile_backends` lower a program to an accelerator. They do not use the sweep on this page.

CPU Candidates
--------------

``alloy/configuration_matrix.toml`` lists every compiler, flag and option. Alloy changes one option at a time, in
stages. It varies these axes:

* **Compiler and language.** Alloy uses each of ``gcc``, ``clang``, ``icx`` and ``nvc`` it finds on ``PATH``, with C23
  and C++20. All objects link LLVM's ``libomp``, so they share one thread pool.
* **Floating-point level.** The levels are ``strict``, ``contract``, ``reciprocal``, ``noerrno``, ``reassoc`` and
  ``fast``. Only reductions and scans use ``reassoc``. Only finite inputs allow ``fast``. Alloy never passes
  ``-ffast-math`` to the linker, because that flag would flush denormals in the whole process.
* **Threads.** A ``serial`` variant serves small loops.
* **Loop tail.** The compiler handles the last elements with a scalar loop, a masked step or a full mask. On SVE,
  DaCe can also write the loop with intrinsics.
* **Math library.** Alloy tries ``libmvec``, SVML, SLEEF and ArmPL. It hides each library's symbols, so two scopes can
  use two libraries.
* **Math approximation.** Alloy offers a cheaper polynomial only when :mod:`alloy.heuristics.ranges` proves the
  input range.
* **Intrinsics.** :mod:`alloy.backend.intrinsics` rewrites simple inner loops with instructions from the checked
  table.

:mod:`alloy.heuristics.prune` drops a candidate that cannot change the code. The report gives the reason.

GPU Candidates
--------------

:mod:`alloy.gpu` tunes each device map for CUDA and HIP. It varies the thread-block shape and can use intrinsics.

* Alloy compiles every shape and reads the compiler's report.
* It ranks a shape by spills, occupancy, warp alignment and register use.
* Profile mode starts from these picks and times their neighbors (:func:`~alloy.gpu.descend`).

Verification
------------

:mod:`alloy.evaluate.verify` puts one candidate into the full program. All other scopes keep their reference. A
separate process runs the program on random inputs, so a crash cannot stop Alloy.

* A ``strict`` build must match the reference bit for bit. Alloy relaxes this rule when the reference itself varies
  between runs, as a parallel sum does.
* Other builds must stay inside HPCAgent-Bench's tolerance. Alloy widens it by the rounding error the SDFG implies,
  :math:`\varepsilon_{\mathrm{acc}} \sqrt{l} \|y\|_\infty`.
* Alloy repeats the calls with several thread counts. This exposes lost updates.

Picking the Winner
------------------

**Profile mode** times each scope inside the running program (:mod:`alloy.evaluate.timing`):

1. It picks sizes larger than the last cache and pins one thread to each core.
2. It times all candidates briefly. You can stop here and resume later. New timing settings start over.
3. It times the best ones again on all cores.
4. It keeps the reference unless a candidate wins clearly. :doc:`measurement` defines a clear win.

**Speculative mode** predicts each candidate's time (:mod:`alloy.heuristics.predict`):

1. It finds the hot loops in the compiled code.
2. ``llvm-mca`` estimates their cycles. Alloy adds the measured memory bandwidth and the cost of starting threads.
3. It keeps the reference unless the predicted gain exceeds ``timing.speculative_margin``.
4. It can split a loop that needs too many registers (:mod:`alloy.heuristics.fission`).

Give speculative mode the sizes you run at with ``running``. Alloy refuses a list that misses a size.

Alloy then verifies all picks together. Every scope returns to its default if that program fails. The report gives the
reason. Profile mode compares with DaCe's own build, so it also checks the program of the defaults. Alloy raises an
error if that program fails too.

Report
------

:mod:`alloy.report` writes ``report.json`` and ``report.md``. The report shows:

1. which instruction sets and loop tails this machine supports,
2. the program's control flow and its scopes,
3. each scope's best candidates, and why Alloy dropped the others,
4. the verdict on the whole program, and the build commands (``best/Makefile``),
5. advice for scopes that do not vectorize or that call ``libm`` (:mod:`alloy.guidance`).
