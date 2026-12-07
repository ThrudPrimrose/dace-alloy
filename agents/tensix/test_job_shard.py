# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""AGENT_SHARD splits the card run's submissions into disjoint batches; the stock references run in every batch."""

import importlib.util
import pathlib

SPEC = importlib.util.spec_from_file_location("card_job", pathlib.Path(__file__).parent / "agents" / "job.py")
assert SPEC is not None and SPEC.loader is not None
JOB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(JOB)


def folders(n: int) -> list[pathlib.Path]:
    root = pathlib.Path("/card")
    return sorted([root / "stock" / "e3_gemm", *(root / "submissions" / f"k{i:02d}" for i in range(n))])


def test_four_batches_cover_every_submission_once_and_repeat_the_references() -> None:
    every = folders(10)
    batches = [JOB.shard(every, f"{i}/4") for i in range(4)]
    subs = [p for b in batches for p in b if p.parent.name == "submissions"]
    assert sorted(subs) == [p for p in every if p.parent.name == "submissions"]
    assert [len(b) for b in batches] == [4, 4, 3, 3]
    assert all(pathlib.Path("/card/stock/e3_gemm") in b for b in batches)


def test_no_shard_runs_every_folder() -> None:
    assert JOB.shard(folders(5), "") == folders(5)
