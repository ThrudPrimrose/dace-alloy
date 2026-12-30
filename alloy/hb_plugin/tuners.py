# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Alloy's optimizer flavors: they tune a DaCe pipeline's SDFG and deliver the library the judge grades."""

import json
import pathlib
import subprocess

from hpcagent_agent.tools.http_json import judge_rank
from hpcagent_bench.harness.envelope import Submission
from hpcagent_bench.harness.optimizers import FlavorOptimizer
from hpcagent_bench.harness.task import Task
from hpcagent_bench.harness.tools import JudgeClient

__all__ = [
    "AlloyProfileOptimizer",
    "AlloyProfileReferenceFPOptimizer",
    "AlloyReferenceOptimizer",
    "AlloySpeculativeOptimizer",
    "AlloyToolStub",
]


class AlloyProfileOptimizer(FlavorOptimizer):
    """Profile mode: Alloy verifies and times the candidates, the judge scores the chosen one."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        from alloy.hb_plugin import adapter

        return adapter.optimize(
            task, pipeline, lambda code, link: self.deliver(task, code, link), self.keep_record, folder=self._workdir
        )


class AlloyProfileReferenceFPOptimizer(FlavorOptimizer):
    """Profile mode at the reference's FP flags: no reassociation, no fast-math, no approximation rung."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        from alloy.hb_plugin import adapter

        return adapter.optimize(
            task, pipeline, lambda code, link: self.deliver(task, code, link), self.keep_record, reference_fp=True,
            folder=self._workdir,
        )  # fmt: skip


class AlloyReferenceOptimizer(FlavorOptimizer):
    """No Alloy: the pipeline's default rendering, the baseline both modes are measured against."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        from alloy.hb_plugin import adapter

        return adapter.reference(task, pipeline, lambda code, link: self.deliver(task, code, link), self.keep_record)


class AlloySpeculativeOptimizer(FlavorOptimizer):
    """Speculative mode: every scope's predicted pick, verified locally and never timed, scored once."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        from alloy.hb_plugin import adapter

        return adapter.speculative(
            task, pipeline, lambda code, link: self.deliver(task, code, link), self.keep_record, self._workdir
        )


class AlloyToolStub(FlavorOptimizer):
    """``alloy_stub``: CI's stand-in for an agent, sending the ``alloy-speculative`` tool's request once. It runs in the
    harness, beside the judge and not behind its router, so it sends it as the bench's own client."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        from alloy.hb_plugin.tools.alloy import SWEEP_TIMEOUT_S, request

        judge = JudgeClient(rank=judge_rank(), timeout=SWEEP_TIMEOUT_S)
        body = request({"kernel": task.kernel}, task.language.text)  # the harness sets no $LANGUAGE
        result = json.loads(judge.post("/alloy/speculative", body))["result"]
        folder = str(result["folder"])
        subprocess.run(["make", "-C", folder], check=True, capture_output=True)  # as an agent would
        library = str(pathlib.Path(folder) / str(result["builds"]))
        return Submission(language=task.language, library=library, workspace_bytes=str(result["workspace_bytes"]))
