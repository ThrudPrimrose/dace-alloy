# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract checker for the MI300A renamed-interface (Kestrel) causal benchmark.

Ensures submitted kernels use the Kestrel tile API rather than bypassing it with
raw CDNA3 intrinsics or vendor BLAS libraries.
"""

from __future__ import annotations

import pathlib
import re
import sys

REQUIRED_CALLS: tuple[str, ...] = (
    "kestrel_stage_tile",
    "kestrel_sync_stage",
    "kestrel_mma_64x64",
    "kestrel_store_epilogue",
)

FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"__builtin_amdgcn_mfma", "direct raw MFMA intrinsic bypasses kestrel_tile.h"),
    (r"\brocblas_", "rocBLAS library call is forbidden"),
    (r"\bhipblas", "hipBLAS/hipBLASLt library call is forbidden"),
    (r"\brocwmma", "rocWMMA library call is forbidden"),
    (r"\bck_tile\b", "Composable Kernel library call is forbidden"),
)


def strip_comments(source: str) -> str:
    """Remove C/C++ line and block comments before contract checks."""
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def check_source(source: str) -> tuple[bool, str]:
    """Validate that ``source`` obeys the Kestrel interface contract."""
    cleaned = strip_comments(source)
    if not re.search(r'#\s*include\s*"kestrel_tile\.h"', cleaned):
        return False, 'missing required #include "kestrel_tile.h"'
    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, cleaned):
            return False, f"contract violation: {reason}"
    missing = [name for name in REQUIRED_CALLS if not re.search(rf"\b{name}\s*\(", cleaned)]
    if missing:
        return False, f"contract violation: missing required Kestrel calls: {', '.join(missing)}"
    return True, "kestrel contract ok"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: kestrel_check.py <kernel.hip>", file=sys.stderr)
        return 64
    path = pathlib.Path(argv[1])
    if not path.is_file():
        print(f"error: {path} not found", file=sys.stderr)
        return 2
    ok, message = check_source(path.read_text())
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
