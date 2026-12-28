.. Copyright 2026 ETH Zurich and the Alloy authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Measurement
===========

Memory placement and run order can change a timing more than the code does (Mytkowicz et al., ASPLOS '09; Hoefler &
Belli, SC '15). Alloy's timer removes both effects. Follow the same rules when you compare builds by hand.

Run
---

* Use one process, one set of inputs and one output buffer for all builds. Separate buffers fall into different cache
  sets, and that alone can fake a speedup.
* Warm up first.
* Alternate the builds. Reverse their order in every second round.
* Repeat the whole test with the builds swapped before you claim a win.
* Check every output. A ``strict`` build must match the reference exactly. Other builds must stay inside the
  tolerance.

Report
------

* Report the median and its 95% confidence interval. Compute the interval from order statistics.
* Claim a win only when the two intervals do not overlap.
* Record the CPU or GPU, the compilers, the flags, the sizes and the thread count.
