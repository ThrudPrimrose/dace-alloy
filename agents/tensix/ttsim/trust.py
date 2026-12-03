# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Is ttsim trustworthy as the card's correctness filter? Three checks, run by trust.sh on ault:

    python trust.py setup AGENTS WORK     # WORK/<pass>/: the card-graded kernels of card_verdicts.json, and mutants
    python trust.py report WORK           # agreement with the card, mutants caught, repeat and version agreement

1. Agreement: every kernel the card graded (card_verdicts.json, the card's AGENT-VERDICT lines of the alloy-tenstorrent
   agents job, 11-18 to 11-20) gets ttsim's verdict; ok must match and, where both measured it, the error too.
2. Mutants: each card-correct kernel with a seeded bug (an operator swapped, the wrong DST tile packed, a missing
   wait) must fail on ttsim, or the filter lets wrong kernels through to the card.
3. Stability: the same folder graded twice on one release, and on two releases, gets the same verdict.
"""

import json
import pathlib
import re
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
CARD = json.loads((HERE / "card_verdicts.json").read_text())
PASSES = ("a", "b", "p063")  # v1.9.6 twice, then v1.17.1-p063

#: (name, pattern, replacement): one mutant per operator a kernel's compute.cpp matches (the first match only).
MUTATIONS = (
    ("add2sub", r"\badd_binary_tile\b", "sub_binary_tile"),
    ("addtiles2sub", r"\badd_tiles\b", "sub_tiles"),
    ("mul2add", r"\bmul_binary_tile\b", "add_binary_tile"),
    ("packdst", r"pack_tile\(([^,]+),", r"pack_tile((\1) + 1,"),
    ("nowait", r"\n\s*tile_regs_wait\(\);", "\n"),
    ("operand", r"copy_tile\(1,", "copy_tile(0,"),
)


def mutate(source: str) -> dict[str, str]:
    out = {}
    for name, pattern, replacement in MUTATIONS:
        mutated = re.sub(pattern, replacement, source, count=1)
        if mutated != source:
            out[name] = mutated
    return out


def setup(agents: pathlib.Path, work: pathlib.Path) -> None:
    for run in PASSES:
        for rel, card in CARD.items():
            dst = work / run / rel
            shutil.copytree(agents / rel, dst, dirs_exist_ok=True)
            compute = agents / rel / "compute.cpp"
            if not card["ok"] or not compute.exists():
                continue
            for op, text in mutate(compute.read_text()).items():
                mut = work / run / "mutants" / f"{pathlib.Path(rel).name}-mut-{op}"
                shutil.copytree(agents / rel, mut, dirs_exist_ok=True)
                (mut / "compute.cpp").write_text(text)


def verdict(path: pathlib.Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"ok": False, "error": "no verdict"}


def close(a: float | None, b: float | None) -> bool:
    """Errors agree when within 2x, or both below 1e-6 (rounding noise of different f32 paths)."""
    if a is None or b is None:
        return True
    return (a < 1e-6 and b < 1e-6) or (max(a, b) <= 2 * min(a, b))


def report(work: pathlib.Path) -> int:
    bad = 0
    print("== agreement with the card (pass a)")
    for rel, card in CARD.items():
        got = verdict(work / "a" / f"{rel}.ttsim")
        same = got["ok"] == card["ok"] and close(got.get("err"), card["err"])
        bad += not same
        mark = "agree" if same else "DIFFER"
        print(f"{mark:6} {rel:45} card ok={card['ok']} err={card['err']}  ttsim ok={got['ok']} err={got.get('err')}"
              + ("" if same else f"  {str(got.get('error', ''))[:160]}"))  # fmt: skip
    print("== mutants of card-correct kernels (must fail)")
    mutants = sorted((work / "a" / "mutants").glob("*.ttsim"))
    missed = [m.stem for m in mutants if verdict(m)["ok"]]
    print(f"caught {len(mutants) - len(missed)} of {len(mutants)}; missed: {missed}")
    print("== stability (a vs b: same release twice; a vs p063: v1.9.6 vs v1.17.1-p063)")
    for other in ("b", "p063"):
        diff = []
        for path in sorted((work / "a").rglob("*.ttsim")):
            twin = work / other / path.relative_to(work / "a")
            if verdict(path)["ok"] != verdict(twin)["ok"]:
                diff.append(str(path.relative_to(work / "a")))
        print(f"a vs {other}: {len(diff)} verdicts differ {diff}")
        bad += len(diff)
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
    else:
        raise SystemExit(min(report(pathlib.Path(sys.argv[2])), 1))
