.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Measurement Methodology
=======================

Every Alloy sweep and A/B study in ``samples/`` follows strict benchmarking hygiene to avoid memory-layout and
ordering bias (Mytkowicz et al., ASPLOS '09; Hoefler & Belli, SC '15).

Buffer Sharing & Ordering
-------------------------

Allocating separate output buffers per variant introduces cache-set and 4K-aliasing artifacts that can create large
spurious speedups. To eliminate placement bias:

* Share one input set and one output buffer across all compared variants inside a single process.
* Alternate the variants back to back, reversing their order on alternate rounds after warmup.
* Re-run with the initial order reversed before claiming a performance win.
* Verify every variant's output against the reference (bit-exact for ``strict``, within the benchmark tolerance band
  for relaxed FP levels).

Reporting
---------

* Report medians with distribution-free 95% confidence intervals from order statistics; require non-overlapping
  intervals to declare a win over the reference.
* Record full environment metadata (CPU/GPU model, compiler versions, flags, problem sizes, thread count).
* Package standalone A/B studies under ``samples/<name>/`` with generated sources, a self-contained harness, and
  a concise explanation of the root cause.
