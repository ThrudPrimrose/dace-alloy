# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generated Tensix programs run on ttsim: each program spelled for tt-metal 0.8x (the pinned image's), run under the
eval contract v2 by ``ttsim_host.py`` inside :data:`alloy.targets.tensix.isa.IMAGE` on the simulator library
(:func:`alloy.targets.tensix.isa.ttsim`), one container for every program given."""

import json
import pathlib
import shutil
import tempfile
from dataclasses import dataclass

import platformdirs

from alloy.jsontype import Json
from alloy.targets.tensix import isa as tensix
from alloy.targets.tensix.lower.split import Options
from alloy.targets.tensix.lower.tasks import programs

__all__ = ["HOST", "Verdict", "default_cache", "parse", "run", "run_tasks"]

HOST = pathlib.Path(__file__).with_name("ttsim_host.py")
#: The container's memory cap: the machine is shared, and the simulator of the whole grid stays well under it.
MEMORY = "4g"
TIMEOUT = 7200
PREFIX = "TENSIXGEN-VERDICT "


@dataclass(frozen=True, slots=True)
class Verdict:
    """One program's run: within the contract's tolerance, its max relative and absolute error, the cores it ran on,
    and the error that stopped it."""

    name: str
    ok: bool
    err: float | None = None
    abs: float | None = None
    cores: int = 0
    error: str = ""


def default_cache() -> pathlib.Path:
    return platformdirs.user_cache_path() / "alloy-ttsim"


def parse(stdout: str) -> list[Verdict]:
    return [Verdict(**json.loads(line[len(PREFIX) :])) for line in stdout.splitlines() if line.startswith(PREFIX)]


def run(folders: list[pathlib.Path], cache: pathlib.Path, image: str = tensix.IMAGE) -> list[Verdict]:
    """The programs in ``folders`` (spelled for tt-metal 0.8x) on ttsim, in this order."""
    library = tensix.ttsim(cache)
    with tempfile.TemporaryDirectory(prefix="alloy_tensixgen_", dir=cache) as tmp:
        work = pathlib.Path(tmp)
        shutil.copy(HOST, work / "ttsim_host.py")
        harness = work / tensix.HARNESS.relative_to(tensix.HERE.parents[2])  # the host imports it by its full name
        harness.parent.mkdir(parents=True)
        shutil.copy(tensix.HARNESS, harness)
        names = []
        for folder in folders:
            shutil.copytree(folder, work / "programs" / folder.name)
            names.append(f"/work/programs/{folder.name}")
        command = f"PYTHONPATH=/work python3 /work/ttsim_host.py {' '.join(names)}"
        done = tensix.in_image(library, work, command, image, MEMORY, TIMEOUT)
        for folder in folders:  # a gate case's outputs (ttsim_host.py: inputs.npz): got.npy, or got_<name>.npy each
            for got in (work / "programs" / folder.name).glob("got*.npy"):
                shutil.copy(got, folder / got.name)
    found = parse(done.stdout)
    if done.returncode != 0 or len(found) != len(folders):
        raise RuntimeError(
            f"the host gave {len(found)} of {len(folders)} verdicts (exit {done.returncode}): {done.stderr[-2000:]}"
        )
    return found


def run_tasks(tasks: list[Json], cache: pathlib.Path, options: Options = Options()) -> list[Verdict]:
    """Each eval task's program, spelled for tt-metal 0.8x with ``options``, run on ttsim in one container."""
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="alloy_tensixgen_src_", dir=cache) as tmp:
        folders = [p.write(pathlib.Path(tmp) / p.name) for p in programs(tasks, "v08", options)]
        return run(folders, cache)
