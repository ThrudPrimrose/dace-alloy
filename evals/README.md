<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Evals of the skill pages

An agent gets the skill pages in its sandbox, so the cases of the packet skills live here, where it cannot read them.
`run.sh` puts a skill and its cases together in a scratch folder and grades it with `claude plugin eval`:

```bash
evals/run.sh alloy                                  # every case of the alloy page
evals/run.sh alloy-isa-cli --case 'sin-*' --runs 1  # options go to claude plugin eval
```

A run calls the Claude API on your account. The report stays local, in the results folder that `run.sh` prints.

A case is a folder `evals/<skill>/<case>/` with `prompt.md`, `case.yaml` (the expected outcome) and `graders/*.md`, one
checkable statement each. `skills/alloy-isa-cli/` ships with its cases in its own `evals/`.
