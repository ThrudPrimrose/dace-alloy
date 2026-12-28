<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Skill Page Evals

These evals test how well a skill page guides an agent. The agent can read its skill pages, so the test cases live
here, out of its sight.

```bash
evals/run.sh alloy                                  # run every case of the alloy page
evals/run.sh alloy-isa-cli --case 'sin-*' --runs 1  # pass options to claude plugin eval
```

`run.sh` copies a skill and its cases into a scratch folder. It then calls `claude plugin eval`. Each run uses the
Claude API on your account. The results stay on your machine, and `run.sh` prints their folder.

To add a case, create `evals/<skill>/<case>/` with three parts:

- `prompt.md` holds the task.
- `case.yaml` holds the expected outcome.
- `graders/*.md` hold one checkable statement each.

`skills/alloy-isa-cli/` keeps its cases in its own `evals/` folder, because it ships with them.
