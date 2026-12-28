# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The TOML files every target shares: its rows, and the recorded verdicts of their checks."""

import datetime
import functools
import json
import pathlib
import tomllib
from collections.abc import Iterable, Mapping

from alloy.jsontype import Json

__all__ = ["load", "sections", "today"]


@functools.lru_cache(maxsize=None, typed=True)
def load(path: pathlib.Path) -> Json:
    """The tables of ``path``."""
    return tomllib.loads(path.read_text())


def sections(name: str, records: Iterable[Mapping[str, object]]) -> list[str]:
    """One ``[[name]]`` table per record, as lines. A field that is ``None`` is left out."""
    lines = []
    for record in records:
        lines += [f"[[{name}]]", *(f"{k} = {json.dumps(v)}" for k, v in record.items() if v is not None), ""]
    return lines


def today() -> str:
    """The UTC date a verdict file records as its run."""
    return datetime.datetime.now(datetime.UTC).date().isoformat()
