.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Related Work
============

Background and related systems relevant to Alloy's per-scope code generation and verification model.

Foundational Infrastructure
---------------------------

* **DaCe / SDFG** (Ben-Nun et al., SC '19, DOI ``10.1145/3295500.3356173``): provides the stateful dataflow IR,
  ``ExternalCall`` outlining, and per-translation-unit compilation.
* **Canonical Parallel Form (CPF)**: provides the canonical parallel loop representation rendered per scope.
* **HPCAgent-Bench**: supplies benchmark manifests, fuzzed input generators, and precision tolerance bands.
* **KernelBench** (Ouyang et al., 2025, ``arXiv:2502.10517``): LLM kernel-generation benchmark.

Autotuning & Code-Variant Search
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - System
     - Relation to Alloy
   * - Halide (Ragan-Kelley et al., PLDI '13)
     - Separates algorithm and schedule; Alloy tunes per-scope code generation and compiler flags on a fixed SDFG
   * - Loop transformation recipes (Rudy et al., 2010)
     - Recipe-driven code generation paired with empirical measurement
   * - Tiramisu (Baghdadi et al., CGO '19)
     - Polyhedral scheduling language targeting schedule spaces rather than per-scope compiler rendering
   * - OpenTuner (Ansel et al., PACT '14)
     - Program-wide search over flags/parameters; Alloy searches and verifies independently per scope
   * - ATLAS (Whaley & Dongarra, SC '98) / FFTW (Frigo & Johnson, 2005)
     - Domain-specific library autotuners (BLAS / FFT codelets)
   * - TVM (Chen et al., OSDI '18) / Ansor (Zheng et al., OSDI '20)
     - Learned cost models for DL tensor operators; Alloy handles general symbolic NumPy/SDFG programs
   * - Milepost GCC (Fursin et al., 2011) / CompilerGym (Cummins et al., CGO '22) / MLGO (Trofin et al., 2021)
     - ML/RL compiler-policy optimization inside the compiler; Alloy operates externally per scope

Vectorization, Math Libraries & Benchmarking
--------------------------------------------

* **Vectorization studies**: Maleki et al. (PACT '11), Callahan et al. (SC '88), Allen & Kennedy (TOPLAS),
  Polly (Grosser et al., PPL '12).
* **Vector math**: SLEEF (Shibata & Petrogalli, TPDS '20, ``arXiv:2001.09258``).
* **Measurement methodology**: Hoefler & Belli (SC '15, DOI ``10.1145/2807591.2807644``), Mytkowicz et al.
  (ASPLOS '09, DOI ``10.1145/1508244.1508275``), Curtsinger & Berger (ASPLOS '13, DOI
  ``10.1145/2451116.2451141``).
