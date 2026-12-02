<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Brief (identical for every configuration; only the "Help" section differs)

You write one AVX-512 kernel for the task in SPEC.md, section "{KERNEL}". Read SPEC.md first: it fixes the
deliverables, the host contract, the inputs and the tolerance. Write the files into this folder.

The last kernel.c in your folder when you finish is the submission. It is graded after the run, on the AVX-512 machine with
the judge's host and inputs: correct first, then fast (the score is its time against our plain reference kernel). No
tool runs your kernel or tells you its correctness or time during the run.

Limits: {LIMITS} (the same for every configuration and model; a run that reaches a limit ends there).

## Help

{HELP}
