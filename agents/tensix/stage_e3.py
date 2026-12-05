# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stages one batch of ttsim-correct Tensix E3 submissions into an alloy-tenstorrent export, for one push to the card.

    agents/tensix/export.sh TREE
    python agents/tensix/stage_e3.py TREE BATCH RUN...   # prints the staged names; commit and push TREE (owner)

    python agents/tensix/stage_e3.py summary RUN...     # ttsim verdict classes per run and task

ttsim (functional, not cycle accurate) grades every episode first: RUN/submissions/<name>.ttsim holds its verdict and
<name>.ttsim.log its log. Each verdict falls in one class (:func:`verdict_class`). The card times the episodes ttsim
found correct and the ones it cannot judge (a simulator limit), never the ones that crash with ttsim intact, do not
build, compute a wrong result, or trip ttsim's undefined-behaviour checks. The card's workflow has 55 minutes, so a push carries SIZE
submissions: batch k (from 0) is the k-th SIZE of the correct ones, sorted by name. TREE/agents keeps the four E3
stock baselines (stock/e3_*) and the batch, nothing else, so the workflow's ``job.py run stock reference generated
submissions`` runs exactly those.
"""

import json
import pathlib
import shutil
import sys

SIZE = 40
#: What the card's host reads from an episode folder (RUN.json: the run record, when the episode has one).
KEEP = ("reader.cpp", "compute.cpp", "writer.cpp", "config.json", "RUN.json")
NEEDED = KEEP[:4]
#: Classes the card runs: correct on ttsim, or a ttsim limit (owner, 12-05). A crash with ttsim intact (an L1 overflow,
#: a missing file, a hang) is the kernel's fault and stays off the card.
TO_CARD = ("ok", "simulator")
#: Log marks of each failing class, first match wins: a build error (tt-metal 0.63 may segfault after one), then
#: ttsim's own error categories (docs/sim_error_handling.md of ttsim).
MARKS = (
    ("build", ("compile failure", "build failed")),
    ("undefined", ("UndefinedBehavior", "UnpredictableValue", "NonContractualBehavior")),
    ("simulator", ("UnsupportedFunctionality", "UnimplementedFunctionality", "AssertionFailure")),
)


def verdict_class(verdict: dict, log: str) -> str:
    """ok, wrong (ran, wrong result), build, undefined (ttsim caught undefined behaviour), simulator (a ttsim limit:
    the card must judge it), or crash (anything else: the kernel failed with ttsim intact, so the card skips it)."""
    if verdict.get("ok") is True:
        return "ok"
    for name, marks in MARKS:
        if any(mark in log for mark in marks):
            return name
    return "wrong" if not verdict.get("error") else "crash"


def classes(runs: list[pathlib.Path]) -> dict[pathlib.Path, str]:
    """The class of every ttsim-graded episode folder of ``runs``."""
    found = {}
    for run in runs:
        for verdict in (run / "submissions").glob("*.ttsim"):
            log = verdict.with_name(verdict.name + ".log")
            text = log.read_text(errors="replace") if log.is_file() else ""
            found[verdict.with_suffix("")] = verdict_class(json.loads(verdict.read_text()), text)
    return found


def correct(runs: list[pathlib.Path]) -> list[pathlib.Path]:
    """Every episode folder of ``runs`` the card should time (class in TO_CARD) that has its kernels, sorted by name."""
    found = [f for f, c in classes(runs).items() if c in TO_CARD and all((f / k).is_file() for k in NEEDED)]
    names = [f.name for f in found]
    assert len(set(names)) == len(names), f"one name in two runs: {sorted(n for n in names if names.count(n) > 1)}"
    return sorted(found, key=lambda f: f.name)


def stage(tree: pathlib.Path, batch: list[pathlib.Path]) -> None:
    """Leave only the E3 stock baselines and ``batch`` in ``tree``/agents."""
    agents = tree / "agents"
    for part in ("submissions", "probes", "reference", "generated"):
        shutil.rmtree(agents / part, ignore_errors=True)
    for folder in (agents / "stock").iterdir():
        if not folder.name.startswith("e3_"):
            shutil.rmtree(folder)
    assert sorted(f.name for f in (agents / "stock").iterdir()) == [
        "e3_attention", "e3_dual_gemm", "e3_gemm", "e3_graupel"], "export.sh first: stock/e3_* missing"  # fmt: skip
    for folder in batch:
        target = agents / "submissions" / folder.name
        target.mkdir(parents=True)
        for name in KEEP:
            if (folder / name).is_file():
                shutil.copy2(folder / name, target / name)


def summary(runs: list[pathlib.Path]) -> str:
    """One line per run and task: how many episodes fall in each class."""
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for folder, kind in classes(runs).items():
        row = counts.setdefault((folder.parent.parent.name, folder.name.split("-")[0]), {})
        row[kind] = row.get(kind, 0) + 1
    return "\n".join(f"{run} {task}: " + " ".join(f"{k} {n}" for k, n in sorted(row.items()))
                     for (run, task), row in sorted(counts.items()))  # fmt: skip


def main(argv: list[str]) -> int:
    if argv[0] == "summary":
        print(summary([pathlib.Path(r) for r in argv[1:]]))
        return 0
    tree, index, runs = pathlib.Path(argv[0]), int(argv[1]), [pathlib.Path(r) for r in argv[2:]]
    found = correct(runs)
    batch = found[index * SIZE : (index + 1) * SIZE]
    assert batch, f"batch {index} is empty: {len(found)} correct submissions make {-(-len(found) // SIZE)} batches"
    stage(tree, batch)
    print(f"batch {index} of {-(-len(found) // SIZE)}: {len(batch)} of {len(found)} correct submissions")
    print("\n".join(f.name for f in batch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
