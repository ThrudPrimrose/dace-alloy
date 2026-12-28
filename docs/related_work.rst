.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Related Work
============

This page lists the systems Alloy builds on and the systems that solve similar problems.

Foundations
-----------

* **DaCe** (Ben-Nun et al., SC '19, DOI ``10.1145/3295500.3356173``) provides the SDFG and the code generator.
* **Canonical Parallel Form (CPF)** provides the parallel loops Alloy renders.
* **HPCAgent-Bench** provides manifests, input generators and tolerances.

Autotuning
----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - System
     - Difference from Alloy
   * - Halide (Ragan-Kelley et al., PLDI '13)
     - Halide searches schedules. Alloy keeps the schedule and tunes the code of each scope.
   * - Tiramisu (Baghdadi et al., CGO '19)
     - Tiramisu offers a language for polyhedral schedules. Alloy needs no schedule.
   * - Loop transformation recipes (Rudy et al., 2010)
     - Recipes describe loop changes and measure them. Alloy tunes the compiler and its flags.
   * - OpenTuner (Ansel et al., PACT '14)
     - OpenTuner picks flags for a whole program. Alloy picks and checks them per scope.
   * - ATLAS (Whaley & Dongarra, SC '98), FFTW (Frigo & Johnson, 2005)
     - These tune one library. Alloy tunes any SDFG.
   * - TVM (Chen et al., OSDI '18), Ansor (Zheng et al., OSDI '20)
     - These learn cost models for tensor operators. Alloy handles general NumPy programs.
   * - Milepost GCC (Fursin et al., 2011), CompilerGym (Cummins et al., CGO '22), MLGO (Trofin et al., 2021)
     - These change decisions inside the compiler. Alloy treats the compiler as a black box.
   * - KernelBench (Ouyang et al., 2025, ``arXiv:2502.10517``)
     - KernelBench measures how well language models write GPU kernels.

Vectorization, Math and Measurement
-----------------------------------

* **Vectorization:** Callahan et al. (SC '88), Allen & Kennedy (TOPLAS), Maleki et al. (PACT '11), Polly (Grosser et
  al., PPL '12).
* **Vector math:** SLEEF (Shibata & Petrogalli, TPDS '20, ``arXiv:2001.09258``).
* **Measurement:** Mytkowicz et al. (ASPLOS '09, DOI ``10.1145/1508244.1508275``), Curtsinger & Berger (ASPLOS '13,
  DOI ``10.1145/2451116.2451141``), Hoefler & Belli (SC '15, DOI ``10.1145/2807591.2807644``).
