<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Agent Studies

These studies ask one question: does Alloy help a language model write fast kernels? Each study picks a target that
models have seen little of.

## Studies

| Study | Target | How the judge times a kernel | Where the agent works |
|---|---|---|---|
| `tensix/` | Tenstorrent Blackhole | `tensix/agents/host.py` runs it 5 times on the card, against ttnn's stock operations | ault, without a compiler |
| `softhier/` | SoftHier v1 | `softhier/host.py` simulates it on GVSoC, against a scalar kernel | ault, in the SoftHier image |
| `gh200/`, `mi300a/`, `avx512/` | CUDA, HIP, C | `accel/host.py` takes the median time of one call | ault or Beverin, in the compiler's image |

`accel/host.py` compares results with a float64 program. `tensix/export.sh` copies Tensix kernels to the
alloy-tenstorrent repository, where the card grades them.

Each study folder holds the same files:

- `SPEC.md` tells the agent the rules.
- `tasks.json` lists the tasks.
- `briefs/` holds the prompts.

Do not edit these files after a study has run. Its results depend on the exact words.

## Run One Agent

```bash
python agents/run_agent.py TASK CONFIG OUT --endpoint ENDPOINT.json --study softhier --tokens 2500000
```

`CONFIG` decides what help the agent gets:

| Configuration | The agent has |
|---|---|
| `none` | the task only |
| `docs` | the vendor's documentation |
| `docs-facts` | the documentation and Alloy's table rows as text (SoftHier only) |
| `tool` | Alloy's `ask` tool |
| `tool-nocheck` | `ask` without the sequence check (SoftHier only) |
| `tool-raw` | `ask` without notes and code (SoftHier only) |
| `docs-score`, `tool-score` | `docs` or `tool`, and the judge's score |

The studies give every run 2.5 million tokens.

## Run a Whole Study

```bash
MODEL=kimik31 agents/e3.sh softhier swissai [TASKS...]
```

`e3.sh` submits one job on ault. The job runs every task and configuration 20 times for one model. The second argument names the
model's endpoint. It can be:

- the run folder of a vLLM serve job,
- a `.json` file for a hosted endpoint,
- `swissai`, which selects `endpoints/swissai-$MODEL.json`.

An endpoint file never holds a key. It names the variable that does (`key_env`). The job reads the keys from a private
file on ault (`KEYS_FILE`). The header of `e3.sh` lists the outputs. Use `e3_beverin.sh` on Beverin.

## Other Files

- `kestrel/` holds a small check with an invented tile interface for the MI300A.
- `tools/` holds the two help tools: `ask` and `docs`.
- `softhier/baseline_ns.json` holds the scalar kernels' simulated times in nanoseconds.
- `test_run_agent.py` tests the runner. CI runs it.
