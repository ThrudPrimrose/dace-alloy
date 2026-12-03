# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The judge of the accelerator E3 studies (gh200: CUDA on GH200, mi300a: HIP on MI300A, avx512: C on an AVX-512 CPU;
each study's SPEC.md): builds a submission into the fixed host (driver.cpp), runs it on the task's inputs, compares
the output with the float64 program, and prints one JSON verdict: ok, the error, the median time of one call over
RUNS processes of CALLS calls (every time kept under ``runs``, loaded by alloy-artifacts/experiments/e3/timings.py).

    python3 host.py check TARGET TASK FOLDER      # the agents' build_check: compile and link only, no run
    python3 host.py grade TARGET TASK FOLDER      # the verdict on stdout and in FOLDER/verdict.json (needs numpy)
    python3 host.py baseline TARGET               # every task's baseline kernel graded: DATA/baseline-TARGET.json
    python3 host.py time TARGET TASK FOLDER PROT  # one timing job (PROT mw1x10, then mw1x10-r2 on another node)
    python3 host.py credit FOLDER                 # both timings combined: FOLDER/credit.json (the paper's speedup)
    python3 host.py data                          # writes the graupel state and float64 rates into DATA (needs the bench)

check needs only the standard library and the target's compiler (inside its image on ault); grade and baseline run
on the target machine. Speedups are over the vendor library (vendor/TARGET/: cuBLASLt on gh200, hipBLASLt on mi300a)
where it has the task, else over the hand-written reference kernel in ref/ (owner, 12-03). Protocol
mw1x10-r2: two timing jobs on different nodes, each alternating candidate and reference processes (10 timed calls a
side, one input), combined in one exact Mann-Whitney test stratified by job; not significant at 0.05 counts 1.0x.
DATA (default /scratch/ybudanaz/agents/accel-data) holds the graupel files.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASKS = {t["name"]: t for t in json.loads((HERE / "tasks.json").read_text())}
DATA = pathlib.Path(os.environ.get("ACCEL_DATA", "/scratch/ybudanaz/agents/accel-data"))
#: The GEMMs are N x N x N, the attention HEADS heads of SEQ queries and keys of HEAD_DIM; graupel is CELLS cells.
N, SEQ, HEADS, HEAD_DIM = 4096, 4096, 16, 64
NVEC, KE = 32768, 90  # 2.95M cells: about 0.24 ms on GH200 (8192 gave 0.061 ms)
CELLS = NVEC * KE
#: A grade or baseline: RUNS separate processes of one warm-up and CALLS timed calls; every time is kept.
SEED, RUNS, CALLS = 2026, 5, 100
#: The timing protocols (timing): 2 rounds of 5 timed calls a side, one input; -r2 is the second, independent job.
PROTOCOLS, ROUNDS, ROUND_REPS, ALPHA = ("mw1x10", "mw1x10-r2"), 2, 5, 0.05
#: f16 kinds: max |got - ref| / max |ref| <= MMA (attention 2 MMA); graupel: |got - ref| <= ABS + REL |ref|.
MMA, ABS, REL = 1e-3, 1e-5, 1e-3
BUILD_TIMEOUT, RUN_TIMEOUT = 300, 900
DRIVER = HERE / "driver.cpp"
#: The libraries a vendor baseline (vendor/TARGET/) links.
VENDOR_LIBS = {"gh200": ["-lcublasLt"], "mi300a": ["-lhipblaslt"]}
#: Per target, a Fortran baseline's (vendor/TARGET/*.f90, ICON's graupel) compile line and the line that links it with
#: driver.cpp's object: OpenACC on GH200 (nvfortran), OpenMP offload on MI300A (amdflang) and on the CPU (gfortran).
FORTRAN = {
    "gh200": (
        ["nvfortran", "-O3", "-acc=gpu", "-gpu=cc90"],
        ["nvfortran", "-acc=gpu", "-gpu=cc90", "-cuda", "-c++libs", "-Mnomain"],
    ),
    "mi300a": (
        ["amdflang", "-O3", "-fopenmp", "--offload-arch=gfx942"],
        ["amdflang", "-fopenmp", "--offload-arch=gfx942", "-L/opt/rocm/lib", "-lamdhip64", "-lstdc++"],
    ),
    "avx512": (
        ["gfortran", "-O3", "-march=x86-64-v4", "-fopenmp", "-ffree-line-length-none"],
        ["gfortran", "-fopenmp", "-lstdc++", "-lm"],
    ),
}
#: Per target: the submission's file, the reference's suffix, and the build line before the sources. gh200 names the
#: gencode: CUDA 13.4's -arch=sm_90a also emits compute_90 PTX, whose ptxas rejects wgmma (Daint, 12-03).
TARGETS = {
    "gh200": (
        "kernel.cu",
        "cu",
        ["nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "-DALLOY_CUDA", "-x", "cu"],
    ),
    "mi300a": ("kernel.hip", "cu", ["hipcc", "-O3", "-std=c++17", "--offload-arch=gfx942", "-DALLOY_HIP", "-x", "hip"]),
    "avx512": ("kernel.c", "c", ["g++", "-O3", "-march=x86-64-v4", "-fopenmp", "-DALLOY_CPU"]),
}


def sizes(kind: str) -> tuple[list[int], int, int]:
    """Bytes of each input, bytes of the output, the kernel's n."""
    if kind == "gemm_epilogue":
        return [2 * N * N] * 3, 2 * N * N, N
    if kind == "dual_gemm":
        return [2 * N * N] * 3, 4 * N * N, N
    if kind == "attention":
        return [2 * HEADS * SEQ * HEAD_DIM] * 3, 2 * HEADS * SEQ * HEAD_DIM, SEQ
    return [4 * 9 * CELLS], 4 * 36 * CELLS, CELLS


def extract_errors(stderr: str) -> str:
    """The compiler's and linker's diagnostic lines (at most 20), else the tail of its output."""
    markers = ("error", "undefined reference", "multiple definition", "cannot find")
    found = [line for line in stderr.splitlines() if any(tok in line.lower() for tok in markers)]
    return "\n".join(found[:20]) if found else stderr[-2000:]


def baseline(target: str, kind: str) -> pathlib.Path:
    """The kernel a submission is timed against: the vendor library's call if vendor/TARGET has the task, else ref/."""
    vendor = HERE / "vendor" / target / f"{kind}.{TARGETS[target][1]}"
    fortran = vendor.with_suffix(".f90")
    return (
        vendor if vendor.is_file() else fortran if fortran.is_file() else HERE / "ref" / f"{kind}.{TARGETS[target][1]}"
    )


def build(target: str, source: pathlib.Path, work: pathlib.Path) -> str:
    """Builds driver.cpp and ``source`` into work/run: the compiler's errors, or ''."""
    head = TARGETS[target][2]
    if source.suffix == ".f90":
        return build_fortran(target, source, work)
    tail = ["-x", "c", str(source), "-x", "none", "-lm"] if target == "avx512" else [str(source)]
    if source.parent.parent.name == "vendor":
        tail += VENDOR_LIBS[target]
    argv = [*head, "-I", str(HERE / "ref"), str(DRIVER), *tail, "-o", str(work / "run")]
    done = subprocess.run(argv, cwd=work, capture_output=True, text=True, check=False, timeout=BUILD_TIMEOUT)
    return "" if done.returncode == 0 else extract_errors(done.stdout + done.stderr)


def build_fortran(target: str, source: pathlib.Path, work: pathlib.Path) -> str:
    """Builds driver.cpp and the Fortran ``source`` into work/run: two objects, linked by the Fortran compiler."""
    compile_, link = FORTRAN[target]
    steps = (
        [*compile_, "-c", str(source), "-o", str(work / "kernel.o")],
        [*TARGETS[target][2], "-I", str(HERE / "ref"), "-c", str(DRIVER), "-o", str(work / "driver.o")],
        [link[0], str(work / "driver.o"), str(work / "kernel.o"), *link[1:], "-o", str(work / "run")],
    )
    for argv in steps:
        done = subprocess.run(argv, cwd=work, capture_output=True, text=True, check=False, timeout=BUILD_TIMEOUT)
        if done.returncode != 0:
            return extract_errors(done.stdout + done.stderr)
    return ""


def check(target: str, name: str, folder: pathlib.Path) -> str:
    """The agents' build_check: the kernel built and linked into the fixed host, "build ok" or the errors. It never
    runs the kernel, so it tells nothing of correctness or time (blind episodes, frozen E3 protocol 12-01)."""
    source = folder / TARGETS[target][0]
    if name not in TASKS:
        return f"build: unknown task {name}"
    if not source.is_file():
        return f"build: no {source.name}"
    with tempfile.TemporaryDirectory(prefix="accel_check_") as tmp:
        try:
            problem = build(target, source, pathlib.Path(tmp))
        except subprocess.TimeoutExpired:
            problem = f"the build ran past {BUILD_TIMEOUT} s"
    return f"build: {problem}" if problem else "build ok"


def inputs(kind: str) -> list[bytes]:
    """The task's inputs: f16 uniform in [-1, 1] (seeded), or graupel's state (DATA/graupel_state.f32)."""
    import numpy as np  # local: check runs without numpy

    if kind == "graupel":
        return [(DATA / "graupel_state.f32").read_bytes()]
    rng = np.random.default_rng(SEED)
    return [rng.uniform(-1.0, 1.0, size // 2).astype("<f2").tobytes() for size in sizes(kind)[0]]


def reference(kind: str, data: list[bytes]) -> np.ndarray:
    """The float64 program on the inputs (graupel: DATA/graupel_ref.f32, the bench's numpy reference in float64)."""
    import numpy as np

    if kind == "graupel":
        return np.fromfile(DATA / "graupel_ref.f32", dtype="<f4").astype(np.float64)
    a, b, c = (np.frombuffer(x, dtype="<f2").astype(np.float64) for x in data)
    if kind == "gemm_epilogue":
        return (1.5 * a.reshape(N, N) @ b.reshape(N, N) + 1.2 * c.reshape(N, N)).ravel()
    if kind == "dual_gemm":
        return np.concatenate([(a.reshape(N, N) @ m.reshape(N, N)).ravel() for m in (b, c)])
    q, k, v = (x.reshape(HEADS, SEQ, HEAD_DIM) for x in (a, b, c))
    score = q @ k.transpose(0, 2, 1) / 8.0
    weight = np.exp(score - score.max(axis=2, keepdims=True))
    return (weight / weight.sum(axis=2, keepdims=True) @ v).ravel()


def compare(kind: str, raw: bytes, ref: np.ndarray) -> tuple[bool, float, str]:
    """Whether the output holds the bound, the error (f16: max |got-ref| / max |ref|; graupel: the worst
    |got-ref| / (ABS + REL |ref|)), and why not."""
    import numpy as np

    got = np.frombuffer(raw, dtype="<f4" if kind == "graupel" else "<f2").astype(np.float64)
    if got.size != ref.size:
        return False, float("inf"), f"wrote {got.size} output values, not {ref.size}"
    if not np.isfinite(got).all():
        return False, float("inf"), "the output holds inf or nan"
    if kind != "graupel":
        bound = 2 * MMA if kind == "attention" else MMA
        error = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30))
        return error <= bound, error, "" if error <= bound else f"max error {error:.3g} of max |ref| above {bound}"
    errors = np.abs(got - ref) / (ABS + REL * np.abs(ref))
    worst = int(errors.argmax())
    ok = bool(errors[worst] <= 1)
    return ok, float(errors[worst]), "" if ok else f"element {worst}: {got[worst]!r}, want {ref[worst]!r}"


def stage(kind: str, work: pathlib.Path) -> list[str]:
    """Writes the task's inputs into work: the paths of in0..in2 (an empty file is a missing input)."""
    data = inputs(kind)
    files = []
    for i in range(3):
        (work / f"in{i}.bin").write_bytes(data[i] if i < len(data) else b"")
        files.append(str(work / f"in{i}.bin"))
    return files


def launch(binary: pathlib.Path, kind: str, files: list[str], reps: int) -> tuple[list[float], bytes] | str:
    """One process of ``binary``: one warm-up and ``reps`` timed calls; the times (ms) and the output, or the error."""
    _, out_bytes, n = sizes(kind)
    out = binary.parent / "out.bin"
    out.unlink(missing_ok=True)
    argv = [str(binary), str(n), str(out_bytes), str(reps), *files, str(out)]
    try:
        done = subprocess.run(argv, cwd=binary.parent, capture_output=True, text=True, check=False, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return f"the run passed {RUN_TIMEOUT} s"
    if done.returncode != 0 or not out.is_file():
        return f"exit {done.returncode}: {(done.stdout + done.stderr)[-1500:]}"
    timed = [line.split()[1:] for line in done.stdout.splitlines() if line.startswith("ALLOY_TIMES")]
    return [float(t) for t in timed[-1]] if timed else [], out.read_bytes()


def provenance() -> dict:
    """Where and when a measurement ran: host, Slurm job, visible device, UTC time."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("HIP_VISIBLE_DEVICES", ""))
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID", ""), "device": device, "at": when}


def summarize(runs: list[list[float]]) -> dict:
    """``ms``: the median of the run medians; ``low``/``high``: the smallest and largest run median (with 5 runs the
    order-statistic interval of the median, 93.75 % coverage)."""
    medians = [statistics.median(times) for times in runs if times]
    if not medians:
        return {"ms": None, "low": None, "high": None}
    return {"ms": statistics.median(medians), "low": min(medians), "high": max(medians)}


def run(target: str, name: str, source: pathlib.Path) -> dict:
    """Builds ``source``, runs RUNS processes of CALLS timed calls on the task's inputs, and checks every output: the
    verdict, with every time under ``runs``."""
    kind = TASKS[name]["kind"]
    verdict: dict = {"target": target, "task": name, "ok": False, "error_ratio": None, "ms": None, "error": "",
                     "source": source.name, "sha256": "", "runs": [], **provenance()}  # fmt: skip
    if not source.is_file():
        return verdict | {"error": f"no {source.name}"}
    verdict["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    ref, worst = reference(kind, inputs(kind)), 0.0
    with tempfile.TemporaryDirectory(prefix="accel_grade_") as tmp:
        work = pathlib.Path(tmp)
        if problem := build(target, source, work):
            return verdict | {"error": f"build: {problem}"}
        files = stage(kind, work)
        for index in range(RUNS):
            result = launch(work / "run", kind, files, CALLS)
            if isinstance(result, str):
                return verdict | {"error": f"run {index}: {result}"}
            times, raw = result
            ok, ratio, why = compare(kind, raw, ref)
            worst = max(worst, ratio)
            if not ok:
                return verdict | {"error_ratio": ratio, "error": f"run {index}: {why}"}
            verdict["runs"].append(times)
    return verdict | {"ok": True, "error_ratio": worst} | summarize(verdict["runs"])


def u_null(m: int, n: int) -> list[int]:
    """How many of the C(m+n, m) rankings without ties give the Mann-Whitney U = 0..m*n (exact null distribution)."""
    rows = [[1] + [0] * (m * n) for _ in range(n + 1)]  # rows[j][u]: rankings of i first-sample and j second values
    for i in range(1, m + 1):
        nxt = [[1] + [0] * (m * n)]
        for j in range(1, n + 1):
            # The largest value is a first-sample one (it beats all j others: U grows by j) or a second-sample one.
            nxt.append([(rows[j][u - j] if u >= j else 0) + nxt[j - 1][u] for u in range(m * n + 1)])
        rows = nxt
    return rows[n]


def u_statistic(fast: list[float], slow: list[float]) -> float:
    """Pairs (x in fast, y in slow) with x < y, ties counting one half."""
    return sum(1.0 if x < y else 0.5 if x == y else 0.0 for x in fast for y in slow)


def stratified_p(strata: list[tuple[list[float], list[float]]]) -> float:
    """Exact two-sided p of the summed U over independent strata (one stratum per timing job; van Elteren with equal
    weights): the null of the sum is the convolution of each stratum's exact U null."""
    counts, total, observed = [1], 1, 0.0
    for cand, base in strata:
        null = u_null(len(cand), len(base))
        counts = [sum(counts[k - u] * null[u] for u in range(len(null)) if 0 <= k - u < len(counts))
                  for k in range(len(counts) + len(null) - 1)]  # fmt: skip
        total *= sum(null)
        observed += u_statistic(cand, base)
    lower = sum(c for k, c in enumerate(counts) if k <= observed)
    upper = sum(c for k, c in enumerate(counts) if k >= observed)
    return min(1.0, 2 * min(lower, upper) / total)


def credit(strata: list[tuple[list[float], list[float]]]) -> dict:
    """The speedup over the reference: the geometric mean over the timings of median(baseline) / median(candidate),
    credited only when the stratified rank test rejects equal times at ALPHA; otherwise 1.0."""
    ratios = [statistics.median(base) / statistics.median(cand) for cand, base in strata]
    speedup = statistics.geometric_mean(ratios)
    p = stratified_p(strata)
    return {"speedup": speedup, "p": p, "credited": speedup if p < ALPHA else 1.0, "timings": len(strata)}


def timing(target: str, name: str, folder: pathlib.Path, protocol: str) -> dict:
    """One timing job of ``protocol``: the submission and the task's :func:`baseline` built once each, then
    ROUNDS alternating processes a side (candidate first) of one warm-up and ROUND_REPS timed calls, on one device in
    one job; every candidate output is checked. Raw times only: :func:`credit` combines the timings."""
    kind = TASKS[name]["kind"]
    record: dict = {"protocol": protocol, "target": target, "task": name, "host": socket.gethostname(),
                    "baseline_source": str(baseline(target, kind).relative_to(HERE)),
                    "device": os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("HIP_VISIBLE_DEVICES", "")),
                    "candidate": [], "baseline": [], "ok": False, "error": ""}  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="accel_time_") as tmp:
        work = pathlib.Path(tmp)
        (work / "cand").mkdir()
        (work / "base").mkdir()
        for side, source in (("cand", folder / TARGETS[target][0]), ("base", baseline(target, kind))):
            if problem := build(target, source, work / side):
                return record | {"error": f"build {side}: {problem}"}
        files, ref = stage(kind, work), reference(kind, inputs(kind))
        for _ in range(ROUNDS):
            for side, key in (("cand", "candidate"), ("base", "baseline")):
                result = launch(work / side / "run", kind, files, ROUND_REPS)
                if isinstance(result, str):
                    return record | {"error": f"{key}: {result}"}
                times, raw = result
                ok, _, why = compare(kind, raw, ref)
                if key == "candidate" and not ok:
                    return record | {"error": f"candidate: {why}"}
                record[key].extend(times)
    return record | {"ok": True}


def data() -> None:
    """The graupel state (HPCAgent-Bench's icon_graupel_rates initializer, NVEC columns x KE levels, float32) and the
    bench's numpy reference on it in float64, written as float32 files into DATA."""
    import numpy as np
    from hpcagent_bench.benchmarks.scientific_computing.structured_grids.icon_graupel_rates import (
        icon_graupel_rates as init,
    )
    from hpcagent_bench.benchmarks.scientific_computing.structured_grids.icon_graupel_rates import (
        icon_graupel_rates_numpy as ref,
    )

    state = [np.asarray(a, dtype=np.float32) for a in init.initialize(NVEC, KE, np.float32)]
    sx2x = np.zeros((6, 6, *state[0].shape))
    ref.icon_graupel_rates(*(a.astype(np.float64) for a in state), sx2x, 1.0e8, 30.0)  # nc (m-3), dt (s)
    DATA.mkdir(parents=True, exist_ok=True)
    np.stack([a.reshape(CELLS) for a in state]).astype("<f4").tofile(DATA / "graupel_state.f32")
    sx2x.reshape(36, CELLS).astype("<f4").tofile(DATA / "graupel_ref.f32")


def main(argv: list[str]) -> int:
    if argv[:1] == ["data"]:
        data()
        return 0
    if len(argv) == 2 and argv[0] == "baseline":
        target = argv[1]
        verdicts = {name: run(target, name, baseline(target, task["kind"])) for name, task in TASKS.items()}
        (DATA / f"baseline-{target}.json").write_text(json.dumps(verdicts, indent=1) + "\n")
        print(json.dumps(verdicts, indent=1))
        return 0 if all(v["ok"] for v in verdicts.values()) else 1
    if len(argv) == 5 and argv[0] == "time" and argv[1] in TARGETS and argv[4] in PROTOCOLS:
        folder = pathlib.Path(argv[3]).resolve()
        record = timing(argv[1], argv[2], folder, argv[4])
        (folder / f"timing-{argv[4]}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps(record))
        return 0 if record["ok"] else 1
    if len(argv) == 2 and argv[0] == "credit":
        folder = pathlib.Path(argv[1]).resolve()
        records = [json.loads((folder / f"timing-{p}.json").read_text()) for p in PROTOCOLS]
        assert all(r["ok"] for r in records), f"{folder}: a timing failed"
        score = credit([(r["candidate"], r["baseline"]) for r in records]) | {"protocol": PROTOCOLS[-1]}
        (folder / "credit.json").write_text(json.dumps(score, indent=1) + "\n")
        print(json.dumps(score))
        return 0
    if len(argv) != 4 or argv[0] not in ("check", "grade") or argv[1] not in TARGETS:
        print(__doc__)
        return 2
    command, target, name, folder = argv[0], argv[1], argv[2], pathlib.Path(argv[3]).resolve()
    if command == "check":
        print(check(target, name, folder))
        return 0
    verdict = run(target, name, folder / TARGETS[target][0])
    (folder / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
