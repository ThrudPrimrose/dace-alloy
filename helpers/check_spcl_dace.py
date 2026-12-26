# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks an environment of ``dace-alloy[dace]``, spcl's DaCe: the ISA layer and the C frontend import and answer, and
every feature of DaCe extended raises the error that names its extra. CI runs it in an environment of its own."""

import importlib

from alloy.flavour import ExtendedOnlyError
from alloy.isa.ask import Feasible, Operand, Request, ask

EXTENDED = ("alloy.api", "alloy.dace_backend", "alloy.gpu", "alloy.tilelower", "alloy.targets.softhier.lower",
            "alloy.targets.tensix.lower")  # fmt: skip


def main() -> None:
    for module in ("alloy.frontend.cnumpy", "alloy.mcpserver"):
        importlib.import_module(module)
    tile = Operand("shared", "f16", (64, 64), "row_major", "b128")
    answer = ask(Request("sm90", "copy", {"src": Operand("global", "f16", (64, 64)), "dst": tile}), verify=False)
    if not isinstance(answer, Feasible):
        raise SystemExit(f"the ISA layer does not answer on spcl's DaCe: {answer}")
    for module in EXTENDED:
        try:
            importlib.import_module(module)
        except ExtendedOnlyError as error:
            print(f"{module}: {error}")
        else:
            raise SystemExit(f"{module} imported on spcl's DaCe; is DaCe extended installed here?")


if __name__ == "__main__":
    main()
