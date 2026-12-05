<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# agents: the agent studies on targets outside the training data

One runner (`run_agent.py`), one pair of help tools (`tools/`: `ask` is the Alloy ISA lookup, `docs` a vendor
documentation tree), and one folder per study with its SPEC.md, tasks.json, briefs and judge.

| Study | Folder | Judge and timing | Where the episode runs |
|---|---|---|---|
| Tenstorrent Blackhole | `tensix/` (`agents/` and `rows/` as in alloy-tenstorrent) | `tensix/agents/host.py` on the card, median of 5 runs against ttnn's stock ops | ault (files only, no compiler); graded on the card by `tensix/export.sh` into alloy-tenstorrent and a push there (Daisytuner) |
| SoftHier v1 | `softhier/` | `softhier/host.py` on GVSoC: simulated ns of the kernel call against a scalar reference kernel | ault, inside the SoftHier v1 image; the `run` tool is the judge itself |

    python agents/run_agent.py TASK CONFIG OUT --endpoint ENDPOINT.json --study tensix|softhier --tokens 2500000

Configurations: `none`, `docs`, `tool`; on SoftHier also `docs-facts` (`docs` over the vendor pages plus `alloy/FACTS.md`, the catalog's rows as text from `agents/tools/facts.py`, no `ask`), `tool-nocheck` (`tool` without `ask ask-all`, the sequence check), `tool-raw` (`tool` answers without notes or code: the raw-instruction granularity), and the feedback configurations `docs-score` and `tool-score`. The Tenstorrent pilot's `facts` configuration is retired: its `page` command is gone. The E3 ablation's budget is 2.5M
tokens per run for every configuration (owner, 11-23). `python agents/test_run_agent.py` is the runner's self-check.

`agents/e3.sh softhier|tensix ENDPOINT [TASKS...]` runs the whole E3 grid of one model (`MODEL`) for one study as one
ault job, against a vLLM serve job's run folder or a hosted endpoint .json that names its keys by variable
(`"key_env": "SWISSAI_RESEARCH_API_KEY*"`); its header says where the outputs go. `ENDPOINT=swissai` takes
`endpoints/swissai-$MODEL.json` (`oss120b`, `qwen38`, `kimik31`, `glm53`), e.g.
`MODEL=kimik31 agents/e3.sh softhier swissai`; the keys come from an owner-only file on ault (`KEYS_FILE`).

`softhier/baseline_ns.json`: the scalar reference's simulated time per task (ns), every reference passing the judge
on GVSoC (ault jobs 921970, 922070, 922085, 11-23).
