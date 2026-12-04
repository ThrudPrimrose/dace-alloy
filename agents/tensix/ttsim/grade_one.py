# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Correctness of one Tensix submission (or stock/ baseline folder) on ttsim: the card's host.graded (the fidelity
ladder), verdict to FOLDER.ttsim (JSON) and one TTSIM-VERDICT line. Runs inside in_image.sh (the card's ttnn 0.63.0
wheel on ttsim).

    python grade_one.py FOLDER

ttsim is functional, not cycle accurate: its verdict says ok or why not, and carries no time (the card times the
correct ones). TTSIM_VERSION names the simulator release in the verdict.
"""

import json
import os
import pathlib
import sys
import traceback

AGENTS = pathlib.Path(__file__).resolve().parent.parent / "agents"
sys.path.insert(0, str(AGENTS.parent / "rows"))
sys.path.insert(0, str(AGENTS))
import host
import ttnn  # pyright: ignore[reportMissingImports] -- only inside the image

host.timed = lambda call, dev: None  # simulator times mean nothing: skip the 5 timed calls


def main(folder: pathlib.Path) -> int:
    dev = ttnn.open_device(device_id=0)
    try:
        verdict = host.graded(dev, folder)  # the grader picks the fidelity, as on the card
    except Exception as err:
        text = "\n".join(x for x in str(err).splitlines() if not x.lstrip().startswith("---"))  # drop the backtrace
        verdict = {"ok": False, "error": f"{type(err).__name__}: {text[:1500]}",
                   "trace": traceback.format_exc()[-3000:]}  # fmt: skip
    finally:
        ttnn.close_device(dev)
    verdict = {"name": folder.name, "device": f"ttsim-bh-{os.environ.get('TTSIM_VERSION', '?')}", **verdict}
    folder.with_name(folder.name + ".ttsim").write_text(json.dumps(verdict, default=str) + "\n")
    print("TTSIM-VERDICT " + json.dumps(verdict, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(pathlib.Path(sys.argv[1]).resolve()))
