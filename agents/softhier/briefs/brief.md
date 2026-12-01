# Brief (identical for every configuration; only the "Help" section differs)

You write one SoftHier v1 kernel for the task in SPEC.md, section "{KERNEL}". Read SPEC.md first: it fixes the
deliverables, the host contract, the inputs and the tolerance. Write the files into this folder.

The last kernel.c in your folder when you finish is the submission. It is graded after the run, on GVSoC with the
judge's host and inputs: correct first, then fast (the score is its simulated time against our scalar reference). No
tool runs your kernel or tells you its correctness or time during the run.

Limits: {LIMITS} (the same for every configuration and model; a run that reaches a limit ends there).

## Help

{HELP}
