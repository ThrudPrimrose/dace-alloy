# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Alloy catalog of one target as one Markdown page, for the docs-facts configuration: the machine model, the
scratchpad limits, and every lookup row (code, how it was checked, notes) of the target's operations.

    python agents/tools/facts.py softhier > FACTS.md

The page holds what ``ask`` would answer for the catalog's rows, as text an agent greps and reads; it holds no
ask-all check, which runs on a list of requests.
"""

import contextlib
import io
import sys

from dace.ordered import OrderedSet

from alloy.isa.__main__ import main

#: The operations the target answers beyond the elementwise ``ops`` list (data movement, matrix, synchronization).
TARGET_OPS = ("mma", "copy", "wait", "fence", "barrier", "broadcast", "reduce_add")
DTYPES = ("f16", "f32", "i32")


def answer(argv: list[str]) -> str:
    """alloy.isa's answer to argv, or '' when it refuses (an op the target or type lacks)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            code = main(argv)
        except SystemExit as stop:
            code = stop.code if isinstance(stop.code, int) else 1
    text = out.getvalue().strip()
    return text if code == 0 and not text.startswith("alloy.isa:") else ""


def page(target: str) -> str:
    ops = [line.split()[0] for line in answer(["ops"]).splitlines() if line.strip()]
    rows = OrderedSet(answer(["lookup", target, op, dtype]) for op in (*ops, *TARGET_OPS) for dtype in DTYPES)
    rows.discard("")
    parts = [f"# Alloy catalog: {target}", "## Machine model", answer(["model", target]), "## Scratchpad limits",
             answer(["limits", target]), f"## Operations ({len(rows)} entries)", *rows]  # fmt: skip
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    sys.stdout.write(page(sys.argv[1]))
