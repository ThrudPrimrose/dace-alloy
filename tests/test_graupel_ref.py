# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Include-path resolution and compilation of graupel_ref.h across accel and SoftHier judges."""

import pathlib
import subprocess
import sys
import types

import pytest

AGENTS = pathlib.Path(__file__).resolve().parents[1] / "agents"
REF_DIR = AGENTS / "accel" / "ref"


def test_graupel_ref_header_compiles_and_defines_gpu_alloy_fn(tmp_path: pathlib.Path) -> None:
    """#include \"graupel_ref.h\" resolves under -I accel/ref and compiles cleanly."""
    header = REF_DIR / "graupel_ref.h"
    assert header.is_file()
    header_text = header.read_text()
    assert "__CUDACC__" in header_text
    assert "__HIPCC__" in header_text
    assert "__host__ __device__" in header_text

    src = tmp_path / "check_graupel.c"
    src.write_text(
        '#include <math.h>\n#include "graupel_ref.h"\nint main(void) { float x[9]={0}, r[36]; graupel_cell(x, r); return 0; }\n'
    )
    out = tmp_path / "check_graupel"
    done = subprocess.run(
        ["cc", "-I", str(REF_DIR), str(src), "-lm", "-o", str(out)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_softhier_toolchain_passes_accel_ref_include_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SoftHier toolchain() includes agents/accel/ref so #include \"graupel_ref.h\" resolves."""
    sys.path.insert(0, str(AGENTS / "softhier"))
    import host as softhier_host

    monkeypatch.setenv("SOFTHIER_SDK", str(tmp_path / "sdk"))
    captured: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> types.SimpleNamespace:
        captured.append(list(argv))
        return types.SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    err = softhier_host.toolchain(tmp_path, "int main(void) { return 0; }\n")
    assert err == ""
    assert len(captured) == 1
    cmd = captured[0]
    assert "-I" in cmd
    assert str(REF_DIR) in cmd
