# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""grade.sh run from inside another Slurm job (no simulator): python -m pytest -x agents/tensix/ttsim/test_grade_sh.py"""

import json
import os
import pathlib
import shutil
import stat
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def executable(path: pathlib.Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def graded_inside_another_job(tmp: pathlib.Path) -> dict:
    """grade.sh copied beside a stub ttsim.sh, run as a step of a job whose own script lives elsewhere (p063.sh)."""
    tools = tmp / "tools"
    tools.mkdir()
    shutil.copy(HERE / "grade.sh", tools / "grade.sh")
    executable(
        tools / "ttsim.sh",
        '#!/bin/bash\necho "{\\"device\\": \\"ttsim-bh-$TTSIM_VERSION\\", \\"ok\\": true}" > "$3.ttsim"\n',
    )
    (tools / "grade_one.py").write_text("")
    bin_ = tmp / "bin"
    bin_.mkdir()
    executable(bin_ / "scontrol", f"#!/bin/bash\necho '   Command={tmp}/outer/p063.sh'\n")
    sub = tmp / "run" / "submissions" / "e3_gemm-kimik31-tool-r1"
    sub.mkdir(parents=True)
    (sub / "run.json").write_text("{}")
    env = os.environ | {"SLURM_JOB_ID": "1", "PATH": f"{bin_}:{os.environ['PATH']}"}
    subprocess.run(["bash", tools / "grade.sh", tmp / "run"], env=env, check=True, capture_output=True)
    return json.loads(sub.with_suffix(".ttsim").read_text())


def test_grading_inside_another_job_runs_the_simulator_beside_grade_sh(tmp_path: pathlib.Path) -> None:
    assert graded_inside_another_job(tmp_path) == {"device": "ttsim-bh-v1.9.6", "ok": True}


def test_grading_without_a_simulator_script_stops_before_writing_any_verdict(tmp_path: pathlib.Path) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    shutil.copy(HERE / "grade.sh", tools / "grade.sh")
    sub = tmp_path / "run" / "submissions" / "e3_gemm-kimik31-tool-r1"
    sub.mkdir(parents=True)
    (sub / "run.json").write_text("{}")
    sut = subprocess.run(["bash", tools / "grade.sh", tmp_path / "run"], capture_output=True, text=True)
    assert sut.returncode != 0 and not sub.with_suffix(".ttsim").exists()
