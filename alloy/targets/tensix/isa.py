# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Tenstorrent Tensix rows (``tensix.toml``) and their verdicts (``tensix_verified.toml``).

A Tensix row is no intrinsic: it is the compute-kernel call that applies an op to a tile in DST, on the SFPU or the
FPU. Rows are verified by running them (``harness.py``) inside a tt-metal image on Tenstorrent's simulator
ttsim, or on a Blackhole. ``python -m alloy.targets.tensix.isa verify`` does the first and records what it saw.

    python -m alloy.targets.tensix.isa verify [--ttsim PATH] [--image REF]   # rerun every row on ttsim, rewrite verdicts
"""

import argparse
import dataclasses
import functools
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Literal

import platformdirs
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from alloy.jsontype import Json
from alloy.targets import verdicts as verdict_files

__all__ = [
    "CARD_PATH",
    "CARD_SPELLING",
    "CARD_VERSION",
    "IMAGE",
    "ROWS_PATH",
    "Row",
    "Rung",
    "Verdict",
    "card_line",
    "card_spelled",
    "card_verdicts",
    "record063",
    "ttsim063_line",
    "ttsim063_verdicts",
    "digest",
    "fidelity",
    "fidelity_errors",
    "fidelity_line",
    "rows",
    "rungs",
    "verdicts",
    "verify",
]

HERE = pathlib.Path(__file__).parent
ROWS_PATH = HERE / "tensix.toml"
VERDICTS_PATH = HERE / "tensix_verified.toml"
#: What the harness prints before each verdict.
PREFIX = "TENSIX-VERDICT "
#: Each FPU row's error at every math fidelity on ttsim with tt-metal 0.63 (:func:`fidelity_errors`).
FIDELITY_PATH = HERE / "tensix_fidelity.toml"
#: The rows measured on a Blackhole card with tt-metal 0.63 (variant card-0.63), beside ttsim's (variant ttsim-0.8x).
CARD_PATH = HERE / "tensix_card.toml"
#: The rows' [v06] spelling on ttsim with the card's tt-metal 0.63 (variant ttsim-0.63): agents/tensix/ttsim runs the
#: harness there (ttsim063_shim), and ``record063`` writes its verdicts. It matches the card where both ran (exp f32
#: rel 0.00173 on both, log f32 failing on both), where the 0.8x run passed them.
TTSIM063_PATH = HERE / "tensix_ttsim063.toml"
#: The tt-metal spelling of the Blackhole card the eval runs on (tt-metal 0.63).
CARD_VERSION = "v06"
#: tt-metal 0.63 call/init spellings for rows recorded as a single 0.8x string in tensix.toml (keeps ttsim digests).
CARD_SPELLING: dict[tuple[str, str], str] = {
    ("select", "call"): "where_fp32_tile(0, 1, 2, 0)",
}
HARNESS = HERE / "harness.py"
#: The tt-metal release image the simulator runs (tt-metal 0.8x, ttnn wheel), pinned: ``latest-rc`` moves.
IMAGE = (
    "ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64"
    "@sha256:254e24eea71325fe7c564dd8e5dd8568af1a402b6a668d6c9d9318c388a16b94"
)
TTSIM_RELEASE = "v1.16.0"
#: Relative error a row must stay under: f32 rows on the FPU read TF32 operands, so the f32 bound is loose.
TOLERANCE = {"f32": 1e-2, "bf16": 5e-2}
RUN_TIMEOUT = 3600


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class Row:
    """One way to apply ``op`` to a tile: a ``kind`` of kernel (unary on the SFPU, binary on the FPU, binary on the
    SFPU), its header under the compute API root, and its ``init`` and ``call`` (per version when tt-metal renamed
    them: ``{"v06": ..., "v08": ...}``)."""

    op: str
    kind: str
    unit: str
    header: str
    init: str | dict[str, str]
    call: str | dict[str, str]
    domain: tuple[float, float]
    note: str = ""
    #: Added after the last recorded ttsim run: the CI job runs it, and ``verify`` records it.
    pending: bool = False
    #: The dtypes the row's call holds for (a templated data format); every dtype of the target when empty.
    dtypes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class Verdict:
    """One row's run at one dtype. ``digest`` is :func:`digest` of the row as it ran."""

    op: str
    dtype: str
    unit: str
    ok: bool
    rel: float | None = None  # None: the run gave no result (TOML has no null, so the record leaves it out)
    error: str = ""
    digest: str = ""
    #: A card record's max absolute error, input range, and the probe that measured it (ttsim records leave them out).
    abs: float | None = None
    domain: tuple[float, float] | None = None
    source: str = ""


def table() -> Json:
    return verdict_files.load(ROWS_PATH)


@functools.lru_cache(maxsize=1, typed=True)
def rows() -> tuple[Row, ...]:
    return tuple(Row(op=op, **row) for op, entries in table()["ops"].items() for row in entries)


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class Rung:
    """A math kernel for ``op`` written on SFPU lanes (SFPI), for when the tile call is less accurate than the caller
    needs: its inline source, the calls that run it on DST tile 0, and the error measured on a Blackhole."""

    op: str
    name: str
    dtype: str
    unit: str
    #: Bound in ulp from the card run: max relative error times 2^24.
    error_ulp: float
    #: Where its error was measured: tt-metal version, device, date, and the run's commit.
    card: str
    init: str
    call: str
    code: str
    note: str = ""
    #: Its run on ttsim with the card's tt-metal (0.63): date, ttsim version, job, and error; "" when not run there.
    ttsim: str = ""


def rungs(op: str, dtype: str) -> tuple[Rung, ...]:
    """The SFPI math kernels of ``op`` at ``dtype``, most accurate first."""
    found = (Rung(op=name, **r) for name, entries in table().get("rungs", {}).items() for r in entries)
    return tuple(sorted((r for r in found if r.op == op and r.dtype == dtype), key=lambda r: r.error_ulp))


def dtypes() -> tuple[str, ...]:
    return tuple(table()["target"]["dtypes"])


def row_dtypes(row: Row) -> tuple[str, ...]:
    """The dtypes ``row`` runs at: its own list (``select`` is float32 only), else every dtype of the target."""
    return row.dtypes or dtypes()


def recorded(path: pathlib.Path = VERDICTS_PATH) -> Json:
    return verdict_files.load(path) if path.is_file() else {}


def digest(row: Row, dtype: str) -> str:
    """What a run of ``row`` at ``dtype`` checked: the kernel kind, unit, header, calls, inputs, bound, and FPU fidelity."""
    checked = [row.kind, row.unit, row.header, row.init, row.call, list(row.domain), dtype, tolerance(row, dtype)]
    checked += [fidelity(row, dtype)] if row.unit == "FPU" else []  # the SFPU reads the same at any fidelity
    return hashlib.sha256(json.dumps(checked).encode()).hexdigest()[:16]


@functools.lru_cache(maxsize=None, typed=True)
def current(path: pathlib.Path) -> dict[tuple[str, str, str], Verdict]:
    """``(op, dtype, unit)`` -> the verdict recorded in ``path`` of that row as it is now: a record of a row changed
    since its run is stale and left out, so the row is unverified until it runs again."""
    now = {(r.op, d, r.unit): digest(r, d) for r in rows() for d in row_dtypes(r)}
    found = (Verdict(**v) for v in recorded(path).get("verdicts", []))
    return {(v.op, v.dtype, v.unit): v for v in found if now.get((v.op, v.dtype, v.unit)) == v.digest}


def verdicts(path: pathlib.Path = VERDICTS_PATH) -> dict[tuple[str, str, str], Verdict]:
    """The ttsim verdicts (variant ttsim-0.8x) of the rows as they are now."""
    return current(path)


def card_verdicts() -> dict[tuple[str, str, str], Verdict]:
    """The card measurements (variant card-0.63) of the rows as they are now."""
    return current(CARD_PATH)


def ttsim063_verdicts() -> dict[tuple[str, str, str], Verdict]:
    """The ttsim runs with tt-metal 0.63 (variant ttsim-0.63) of the rows as they are now."""
    return current(TTSIM063_PATH)


def ttsim063_line(row: Row, dtype: str) -> str:
    """The ttsim-0.63 record of ``row`` at ``dtype`` as one line, or "" when there is no current record of it."""
    verdict = ttsim063_verdicts().get((row.op, dtype, row.unit))
    if verdict is None:
        return ""
    where = f"on ttsim {recorded(TTSIM063_PATH).get('ttsim', '')} with tt-metal 0.63 (the card's), the [v06] spelling"
    if verdict.ok:
        return f"    checked {where}: max rel error {verdict.rel:.3g}"
    why = (
        verdict.error[:200]
        if verdict.error
        else f"max rel error {verdict.rel:.3g} over the bound {tolerance(row, dtype):g}"
    )
    return f"    FAILED {where}: {why}"


def verdict_lines(found: list[Verdict]) -> list[str]:
    """``found`` as the ``[[verdicts]]`` tables of a verdict file."""
    records = ({"op": v.op, "dtype": v.dtype, "unit": v.unit, "ok": v.ok, "rel": v.rel, "error": v.error or None,
                "digest": v.digest or None} for v in found)  # fmt: skip
    return verdict_files.sections("verdicts", records)


def parsed(output: str) -> list[Verdict]:
    """The harness's TENSIX-VERDICT lines in ``output``, each with the digest of its row."""
    by_key = {(r.op, r.unit): r for r in rows()}
    lines = (line.removeprefix(PREFIX) for line in output.splitlines() if line.startswith(PREFIX))
    found = (Verdict(**json.loads(line)) for line in lines)
    return [dataclasses.replace(v, digest=digest(by_key[v.op, v.unit], v.dtype)) for v in found]


def record063(output: str, release: str) -> list[Verdict]:
    """The harness's ``output`` of a ttsim-0.63 run of every row, written to :data:`TTSIM063_PATH`."""
    found = parsed(output)
    head = [
        "# Written by `python -m alloy.targets.tensix.isa record063`: every tensix.toml row, its [v06] spelling, on ttsim with",
        "# the card's tt-metal 0.63 (ttnn 0.63.0 wheel, tt-metalium v0.63.0 image), agents/tensix/ttsim.",
        'variant = "ttsim-0.63"',
        f'run = "{verdict_files.today()}"',
        f'ttsim = "{release}"',
        'note = "SFPLOADMACRO and the exp FAST_APPROX path disabled (ttsim does not model SFPLOADMACRO); f32 rows ran with fp32_dest_acc_en and UnpackToDestFp32, each row at alloy.targets.tensix.isa.fidelity (HiFi2; HiFi3 for f32 mul and mma)"',
        "",
    ]
    TTSIM063_PATH.write_text("\n".join([*head, *verdict_lines(found)]))
    verdict_files.load.cache_clear()
    current.cache_clear()
    return found


def card_line(row: Row, dtype: str) -> str:
    """The card-0.63 record of ``row`` at ``dtype`` as one line, or "" when the card has no current record of it."""
    verdict = card_verdicts().get((row.op, dtype, row.unit))
    if verdict is None or verdict.domain is None:
        return ""
    lo, hi = verdict.domain
    state = "within" if verdict.ok else "OUTSIDE"
    return (
        f"    measured on a Blackhole card with tt-metal 0.63, the [v06] spelling, x in [{lo:g}, {hi:g}]: "
        f"max rel error {verdict.rel:.3g}, max abs error {verdict.abs:.3g} ({state} the row's bound "
        f"{TOLERANCE[dtype]:g} rel; {verdict.source})"
    )


def spelled(value: str | dict[str, str], version: str) -> str:
    return value if isinstance(value, str) else value[version]


def card_spelled(row: Row, field: Literal["init", "call"]) -> str:
    """The tt-metal 0.63 (Blackhole card) spelling of ``row``'s ``init`` or ``call``."""
    override = CARD_SPELLING.get((row.op, field))
    if override is not None:
        return override
    return spelled(row.init if field == "init" else row.call, CARD_VERSION)


def tolerance(row: "Row", dtype: str) -> float:
    """The relative error a run of ``row`` may show: none for a move, which changes no bit. Else per dtype."""
    return 0.0 if row.kind in ("move", "layout") else TOLERANCE[dtype]


def fidelity(row: "Row", dtype: str) -> str:
    """The math fidelity ``row`` runs at: HiFi2, the fewest FPU passes that keep every bf16 row and every reduction
    within its bound; HiFi3 for an f32 product on the FPU (mul, mma), which misses 1e-2 at HiFi2 (1.6e-2, 1.1e-2)."""
    return "HiFi3" if dtype == "f32" and row.unit == "FPU" and row.op in ("mul", "mma") else "HiFi2"


@functools.lru_cache(maxsize=1, typed=True)
def fidelity_table() -> dict[tuple[str, str], dict[str, float]]:
    found = verdict_files.load(FIDELITY_PATH)["fpu"]
    return {(e["op"], e["dtype"]): dict(e["rel"]) for e in found}


def fidelity_errors(op: str, dtype: str) -> dict[str, float]:
    """FPU row ``op`` at ``dtype``: math fidelity -> its max relative error on ttsim with tt-metal 0.63. Empty for a
    row off the FPU, which reads the same at every fidelity."""
    return dict(fidelity_table().get((op, dtype), {}))


def fidelity_line(row: "Row", dtype: str) -> str:
    """The math fidelity ``row`` runs at and, on the FPU, its error at every fidelity, as one line."""
    line = f"    math_fidelity {fidelity(row, dtype)}"
    if errors := fidelity_errors(row.op, dtype):
        measured = ", ".join(f"{level} {rel:.2g}" for level, rel in errors.items())
        line += (
            f"; max rel error on ttsim with tt-metal 0.63: {measured} (bound {tolerance(row, dtype):g}); fewer FPU "
            "passes (LoFi 1, HiFi4 4) run faster and keep fewer mantissa bits of each product"
        )
    return line


def harness_rows() -> list[Json]:
    """Every row at each of its dtypes, as the harness reads them."""
    return [
        {"op": r.op, "dtype": d, "kind": r.kind, "unit": r.unit, "header": r.header, "init": r.init, "call": r.call,
         "domain": list(r.domain), "tol": tolerance(r, d), "fidelity": fidelity(r, d)}
        for r in rows()
        for d in row_dtypes(r)
    ]  # fmt: skip


def ttsim(cache: pathlib.Path) -> pathlib.Path:
    """The Blackhole ttsim library of :data:`TTSIM_RELEASE` with its SoC descriptor beside it, downloaded once."""
    folder = cache / f"bh-{TTSIM_RELEASE}"
    library = folder / "libttsim.so"
    if not library.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/tenstorrent/ttsim/releases/download/{TTSIM_RELEASE}/libttsim_bh.so"
        subprocess.run(["curl", "-fsSL", "-o", str(library), url], check=True, timeout=600)
    return library


def in_image(
    library: pathlib.Path, work: pathlib.Path, command: str, image: str, memory: str, timeout: float
) -> subprocess.CompletedProcess[str]:
    """``command`` inside ``image`` on the simulator ``library``, with ``work`` mounted as /work and a ``memory`` cap.

    The image's SoC descriptor is copied beside the library, as tt-metal before 0.83 needs. A torch wheel the image
    lacks is installed, and cached beside the library's folder.
    """
    if shutil.which("docker") is None:
        raise RuntimeError("docker is not on PATH: ttsim runs inside a tt-metal image")
    wheels = library.parent.parent / "uv"
    wheels.mkdir(parents=True, exist_ok=True)
    script = (
        "set -e; source /opt/venv/bin/activate; "
        "cp $(python3 -c 'import ttnn,os;print(os.path.dirname(ttnn.__file__))')"
        "/tt_metal/soc_descriptors/blackhole_140_arch.yaml /sim/soc_descriptor.yaml; "
        "(python3 -c 'import torch' 2>/dev/null || uv pip install -q --python /opt/venv/bin/python3 torch "
        f"--index-url https://download.pytorch.org/whl/cpu); {command}"
    )
    return subprocess.run(
        ["docker", "run", "--rm", "--memory", memory, "-v", f"{library.parent}:/sim", "-v", f"{work}:/work",
         "-v", f"{wheels}:/uvcache", "-e", "UV_CACHE_DIR=/uvcache",
         "-e", "TT_METAL_SIMULATOR=/sim/libttsim.so", "-e", "TT_METAL_SLOW_DISPATCH_MODE=1",
         # ttsim does not model SFPLOADMACRO; tt-metal then takes its plain SFPU path
         "-e", "TT_METAL_DISABLE_SFPLOADMACRO=1",
         # the container runs as root: a __pycache__ in /work could not be removed here
         "-e", "PYTHONDONTWRITEBYTECODE=1", image, "bash", "-c", script],
        capture_output=True, text=True, check=False, timeout=timeout,
    )  # fmt: skip


def run_harness(library: pathlib.Path, image: str, ops: tuple[str, ...] = ()) -> list[Verdict]:
    """The harness over every row (or the rows of ``ops``) inside ``image`` on the simulator ``library`` (its folder
    mounted as /sim)."""
    chosen = [r for r in harness_rows() if not ops or r["op"] in ops]
    with tempfile.TemporaryDirectory(prefix="alloy_tensix_") as tmp:
        work = pathlib.Path(tmp)
        (work / "rows.json").write_text(json.dumps(chosen))
        shutil.copy(HARNESS, work / "tensix_harness.py")
        done = in_image(library, work, "python3 /work/tensix_harness.py /work/rows.json", image, "6g", RUN_TIMEOUT)
    found = parsed(done.stdout)
    if done.returncode != 0 or len(found) != len(chosen):
        raise RuntimeError(
            f"the harness gave {len(found)} of {len(chosen)} verdicts (exit {done.returncode}): {done.stderr[-1500:]}"
        )
    return found


def verdicts_text(found: list[Verdict], library: pathlib.Path, image: str) -> str:
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    head = [
        "# Written by `python -m alloy.targets.tensix.isa verify`: every tensix.toml row run on ttsim (simulated Blackhole).",
        f'run = "{verdict_files.today()}"',
        f'image = "{image}"',
        f'ttsim = "{TTSIM_RELEASE} sha256:{digest}"',
        'note = "SFPLOADMACRO disabled (ttsim does not model it); f32 SFPU rows ran with fp32_dest_acc_en and UnpackToDestFp32, each row at alloy.targets.tensix.isa.fidelity (HiFi2; HiFi3 for f32 mul and mma)"',
        "",
    ]
    return "\n".join([*head, *verdict_lines(found)])


def verify(cache: pathlib.Path, image: str = IMAGE, ops: tuple[str, ...] = ()) -> list[Verdict]:
    """Every row run on ttsim, or only the rows of ``ops``. The verdicts rewrite :data:`VERDICTS_PATH`. With ``ops``,
    the other rows keep their records, which must come from the same image."""
    library = ttsim(cache)
    found = run_harness(library, image, ops)
    kept: list[Verdict] = []
    if ops:
        record = recorded()
        if record.get("image") != image:
            raise RuntimeError(f"the record ran {record.get('image')}, not {image}: verify every row")
        kept = [Verdict(**v) for v in record.get("verdicts", []) if v["op"] not in ops]
    VERDICTS_PATH.write_text(verdicts_text([*kept, *found], library, image))
    verdict_files.load.cache_clear()
    current.cache_clear()
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m alloy.targets.tensix.isa", description=__doc__)
    parser.add_argument("command", choices=("verify", "record063"))
    parser.add_argument(
        "--cache",
        type=pathlib.Path,
        default=platformdirs.user_cache_path() / "alloy-ttsim",
    )
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--ops", nargs="*", default=[], help="run only these ops' rows; the others keep their records")
    parser.add_argument("--verdicts", type=pathlib.Path, help="record063: the TENSIX-VERDICT lines of the run")
    parser.add_argument("--release", default="", help="record063: the ttsim release the run used")
    args = parser.parse_args(argv)
    if args.command == "record063":
        found = record063(args.verdicts.read_text(), args.release)
    else:
        found = verify(args.cache, args.image, tuple(args.ops))
    failed = [v for v in found if not v.ok]
    for v in found:
        print(
            f"{v.op:6} {v.dtype:5} {v.unit:5} {'ok' if v.ok else 'FAIL'} {v.rel if v.rel is not None else v.error[:120]}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
