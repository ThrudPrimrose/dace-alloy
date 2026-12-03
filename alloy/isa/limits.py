# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The on-chip memory budgets of limits.toml, and whether a kernel's static and dynamic bytes fit them."""

import pathlib
import tomllib

LIMITS = tomllib.loads((pathlib.Path(__file__).resolve().parent / "limits.toml").read_text())
#: Machine names an agent may use for a target.
ALIASES = {"gh200": "sm90", "h100": "sm90", "cuda": "sm90", "mi300a": "gfx942", "mi300": "gfx942", "hip": "gfx942",
           "mi250x": "gfx90a", "blackhole": "tensix", "tenstorrent": "tensix"}  # fmt: skip


def lines(target: str, static: int | None = None, dynamic: int | None = None) -> list[str]:
    """The target's budgets; with byte counts, each budget's verdict (fits, or over by how many bytes)."""
    name = ALIASES.get(target.lower(), target.lower())
    if name not in LIMITS:
        raise KeyError(f"{target}: no software-managed on-chip memory recorded (targets: {', '.join(LIMITS)})")
    entry = LIMITS[name]
    out = [f"{name} {entry['memory']}"]
    asked = {"static": static or 0, "dynamic": dynamic or 0}
    for limit in entry["limit"]:
        size = f"{limit['bytes']} B ({limit['bytes'] / 1024:g} KiB)" if "bytes" in limit else f"{limit['count']}"
        out.append(f"  {limit['name']}: {size}: {limit['rule']}")
        out.append(f"    source: {limit['source']}")
        if (static is not None or dynamic is not None) and "bytes" in limit:
            used = sum(asked[part] for part in limit["counts"])
            over = used - limit["bytes"]
            verdict = "fits" if over <= 0 else f"OVER by {over} B"
            out.append(f"    {' + '.join(limit['counts'])} = {used} B: {verdict}")
    return out
