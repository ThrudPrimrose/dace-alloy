# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every episode attempt of the E3 runs in one table: finished (run.json), superseded (archived by e3_episodes.sh),
and cut (a job that ended while the attempt ran; before 6a0c608 its folder was deleted, so its tokens are unknown).

Usage (on ault): python e3_ledger.py OUT.csv RUN [RUN ...]

A job's cut attempts are inferred: e3_episodes.sh hands episodes to `xargs -P JOBS` in episodes.txt order, so when a
job is cut the attempts in flight are the JOBS lowest-index episodes without a run.json written before the job ended.
"""

import csv
import datetime
import json
import pathlib
import re
import subprocess
import sys

#: Job states that end an episodes job before xargs finished; `timeout 23.5h` in job.sh ends one as COMPLETED.
CUT_STATES = ("CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY")
TIMEOUT_SECONDS = 23.5 * 3600


def in_flight(order: list[str], finished_at: dict[str, float], end: float, jobs: int) -> list[str]:
    """The episodes a job ending at `end` was running: the `jobs` first in `order` not finished by then."""
    return [e for e in order if finished_at.get(e, float("inf")) > end][:jobs]


def transcript_tokens(path: pathlib.Path) -> int | None:
    """Total tokens of a transcript.jsonl (sum of each turn's usage), None without one."""
    if not path.is_file():
        return None
    total = 0
    for line in path.open():
        usage = json.loads(line).get("usage") or {}
        total += usage.get("total_tokens", 0)
    return total


def seconds(stamp: str) -> float | None:
    return None if stamp in ("Unknown", "None", "") else datetime.datetime.fromisoformat(stamp).timestamp()


def elapsed(text: str) -> float:
    days, rest = text.split("-") if "-" in text else ("0", text)
    h, m, s = rest.split(":")
    return int(days) * 86400 + int(h) * 3600 + int(m) * 60 + int(s)


def setting(script: str, name: str) -> str:
    """A NAME=value of job.sh."""
    found = re.search(rf"\b{name}=(\S+)", script)
    assert found is not None, f"job.sh sets no {name}"
    return found.group(1)


def kept_rows(run: pathlib.Path, order: list[str]) -> list[dict[str, object]]:
    """Attempts whose record exists: finished episodes (run.json) and archived cut ones (RUN/superseded)."""
    sub = run / "submissions"
    rows: list[dict[str, object]] = []
    for e in order:
        if (sub / e / "run.json").is_file():
            info = json.loads((sub / e / "run.json").read_text())
            rows.append(
                dict(
                    episode=e,
                    attempt="finished",
                    job="",
                    tokens=info.get("tokens"),
                    ended=info.get("ended"),
                    evidence="run.json",
                    log=str(sub / f"{e}.log"),
                )
            )
    rows.extend(
        dict(
            episode=old.name.rsplit("-", 2)[0],
            attempt="superseded",
            job="",
            tokens=transcript_tokens(old / "episode" / "transcript.jsonl"),
            ended="cut",
            evidence="superseded folder",
            log=str(old / "episode.log"),
        )
        for old in sorted((run / "superseded").glob("*"))
    )
    return rows


def cut_rows(run: pathlib.Path, order: list[str], jobs: int, archived: set[str]) -> list[dict[str, object]]:
    """Attempts a job end cut: inferred from sacct, plus those an rm error in a job log names."""
    sub = run / "submissions"
    finished_at = {e: (sub / e / "run.json").stat().st_mtime for e in order if (sub / e / "run.json").is_file()}
    # An rm error in a job log names a cut attempt directly (the old e3_episodes.sh raced a dying attempt).
    known = {
        e: out.stem.split("-")[1]
        for out in run.glob("e3-*.out")
        for e in re.findall(r"cannot remove '[^']*/submissions/([^'/]+)'", out.read_text(errors="replace"))
    }
    ids = sorted(out.stem.split("-")[1] for out in run.glob("e3-*.out"))
    acct = (
        subprocess.run(
            ["sacct", "-X", "-n", "-P", "-j", ",".join(ids), "-o", "jobid,state,end,elapsed"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if ids
        else ""
    )
    rows: list[dict[str, object]] = []
    for line in acct.splitlines():
        job, state, end, took = line.split("|")
        stamp = seconds(end)
        if stamp is None or not (state.split()[0] in CUT_STATES or elapsed(took) >= TIMEOUT_SECONDS):
            continue
        rows.extend(
            dict(
                episode=e,
                attempt="cut",
                job=job,
                tokens="see superseded" if e in archived else "",
                ended=f"{state.split()[0]} {end}",
                evidence="rm error in job log" if e in known else "inferred from job end",
                log="",
            )
            for e in in_flight(order, finished_at, stamp, jobs)
        )
    inferred = {r["episode"] for r in rows}
    rows.extend(
        dict(episode=e, attempt="cut", job=job, tokens="", ended="", evidence="rm error in job log", log="")
        for e, job in sorted(known.items())
        if e not in inferred
    )
    return rows


def run_rows(run: pathlib.Path) -> list[dict[str, object]]:
    script = (run / "job.sh").read_text()
    model, jobs = setting(script, "MODEL"), int(setting(script, "JOBS"))
    order = []
    for line in (run / "episodes.txt").read_text().splitlines():
        task, config, *rep = line.split()
        order.append(f"{task}-{model}-{config}-r{rep[0] if rep else 1}")
    kept = kept_rows(run, order)
    archived = {str(r["episode"]) for r in kept if r["attempt"] == "superseded"}
    return kept + cut_rows(run, order, jobs, archived)


def main() -> None:
    out, runs = pathlib.Path(sys.argv[1]), [pathlib.Path(p) for p in sys.argv[2:]]
    fields = ["run", "episode", "attempt", "job", "tokens", "ended", "evidence", "log"]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            for row in run_rows(run):
                writer.writerow(dict(run=f"{run.parent.name}/{run.name}", **row))


if __name__ == "__main__":
    main()
