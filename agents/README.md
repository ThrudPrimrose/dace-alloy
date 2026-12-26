<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# agents: the agent studies on targets outside the training data

One runner (`run_agent.py`), one pair of help tools (`tools/`: `ask` is the Alloy ISA lookup, `docs` a vendor
documentation tree), and one folder per study with its SPEC.md, tasks.json, briefs and judge.

| Study | Folder | Judge and timing | Where the episode runs |
|---|---|---|---|
| Tenstorrent Blackhole | `tensix/` (`agents/` and `rows/` as in alloy-tenstorrent) | `tensix/agents/host.py` on the card, median of 5 runs against ttnn's stock ops | ault (files only, no compiler); graded on the card by `tensix/export.sh` into alloy-tenstorrent and a push there (Daisytuner) |
| SoftHier v1 | `softhier/` | `softhier/host.py` on GVSoC: simulated ns of the kernel call against a scalar reference kernel | ault, inside the SoftHier v1 image; the `run` tool is the judge itself |
| GH200 (CUDA), MI300A (HIP), AVX-512 CPU (C) | `gh200/`, `mi300a/`, `avx512/` | `accel/host.py` on the target: median time of one call, against the float64 program | ault or Beverin (`e3_beverin.sh`), in the image of the target's compiler |

    python agents/run_agent.py TASK CONFIG OUT --endpoint ENDPOINT.json --study tensix|softhier|gh200|mi300a|avx512 --tokens 2500000

| Configuration | The agent has |
|---|---|
| `none` | the task only |
| `docs` | the vendor documentation |
| `docs-facts` | the vendor pages and Alloy's rows as text (SoftHier) |
| `tool` | Alloy's `ask` |
| `tool-nocheck`, `tool-raw` | `tool` without the sequence check, or without notes and code (SoftHier) |
| `docs-score`, `tool-score` | `docs` or `tool`, and the judge's score of a submission |

Every configuration has 2.5M tokens per run. `python agents/test_run_agent.py` checks the runner itself, and CI runs it.

`agents/e3.sh softhier|tensix|gh200|mi300a|avx512 ENDPOINT [TASKS...]` runs the whole E3 grid of one model (`MODEL`) for one study as one
ault job, against a vLLM serve job's run folder or a hosted endpoint .json that names its keys by variable
(`"key_env": "SWISSAI_RESEARCH_API_KEY*"`); its header says where the outputs go. `ENDPOINT=swissai` takes
`endpoints/swissai-$MODEL.json` (`oss120b`, `qwen38`, `kimik31`, `glm53`), e.g.
`MODEL=kimik31 agents/e3.sh softhier swissai`; the keys come from an owner-only file on ault (`KEYS_FILE`).

`softhier/baseline_ns.json`: the scalar reference's simulated time per task (ns), every reference passing the judge
on GVSoC (ault jobs 921970, 922070, 922085, 11-23).
