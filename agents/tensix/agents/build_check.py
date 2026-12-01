# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline static build_check for Tenstorrent Blackhole (tt-metal v0.63.0 / tt-llk) agent submissions.

    python3 build_check.py check TASK FOLDER

Validates ``config.json`` and the tt-metal 0.63 entry-point/header contract across ``reader.cpp`` (BRISC),
``writer.cpp`` (NCRISC), and ``compute.cpp`` (TRISC0/1/2), then cross-compiles all five RISC-V device translation
units against the pinned tt-metal v0.63.0 + tt-llk Blackhole headers (``-c``, no link, no device, no execution).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

BUILD_TIMEOUT = 180
VALID_FIDELITIES = frozenset({"HiFi4", "HiFi3", "HiFi2", "LoFi"})
FIDELITY_CODE = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
VALID_CB_FORMATS = frozenset({"float32", "bfloat16"})
FORBIDDEN_INCLUDES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r'#\s*include\s*[<"]tt_metal/tt_metal\.hpp[>"]'),
        "host header tt_metal/tt_metal.hpp cannot be included in device kernels",
    ),
    (
        re.compile(r'#\s*include\s*[<"]tensor_accessor\.h[>"]'),
        'use #include "dataflow_api.h", never "tensor_accessor.h"',
    ),
    (
        re.compile(r'#\s*include\s*[<"]api/compute/'),
        'tt-metal 0.63 uses "compute_kernel_api/...", not "api/compute/..."',
    ),
    (re.compile(r'#\s*include\s*[<"]api/dataflow/'), 'tt-metal 0.63 uses "dataflow_api.h", not "api/dataflow/..."'),
)
ERROR_MARKERS = (
    "error:",
    "fatal error:",
    "undefined reference",
    "no matching function",
    "was not declared",
    "not declared",
)
TRISC_ROLES: tuple[tuple[str, int, str, str], ...] = (
    ("trisc_unpack", 0, "TRISC_UNPACK", "unpack"),
    ("trisc_math", 1, "TRISC_MATH", "math"),
    ("trisc_pack", 2, "TRISC_PACK", "pack"),
)


def extract_errors(stderr: str) -> str:
    """Keep concise compiler diagnostic lines for Blackhole kernel builds."""
    found = [line for line in stderr.splitlines() if any(tok in line.lower() for tok in ERROR_MARKERS)]
    return "\n".join(found[:20]) if found else stderr[-2000:]


def validate_config(folder: pathlib.Path) -> tuple[dict[str, object] | None, list[str]]:
    """Validate ``config.json`` schema against SPEC.md without touching hardware."""
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        return None, ["missing config.json"]
    try:
        raw = json.loads(cfg_path.read_text())
    except json.JSONDecodeError as exc:
        return None, [f"config.json: invalid JSON ({exc.msg})"]
    if not isinstance(raw, dict):
        return None, ["config.json: top-level value must be a JSON object"]
    errors: list[str] = []
    fidelity = raw.get("math_fidelity", "HiFi4")
    if fidelity not in VALID_FIDELITIES:
        errors.append(f"config.json: math_fidelity must be one of {sorted(VALID_FIDELITIES)}, got {fidelity!r}")
    unpack_list = raw.get("unpack_to_dest_fp32", [])
    if not isinstance(unpack_list, list) or not all(isinstance(i, int) and 0 <= i < 32 for i in unpack_list):
        errors.append("config.json: unpack_to_dest_fp32 must be a list of CB indices in 0..31")
    extra_cbs = raw.get("extra_cbs", [])
    if not isinstance(extra_cbs, list):
        errors.append("config.json: extra_cbs must be a list of {index, tiles, format} objects")
    else:
        for idx, item in enumerate(extra_cbs):
            if not isinstance(item, dict):
                errors.append(f"config.json: extra_cbs[{idx}] must be an object")
                continue
            cb_idx, tiles, fmt = item.get("index"), item.get("tiles"), item.get("format")
            if not isinstance(cb_idx, int) or not (0 <= cb_idx < 32):
                errors.append(f"config.json: extra_cbs[{idx}].index must be int in 0..31")
            if not isinstance(tiles, int) or tiles <= 0:
                errors.append(f"config.json: extra_cbs[{idx}].tiles must be a positive int")
            if fmt not in VALID_CB_FORMATS:
                errors.append(f"config.json: extra_cbs[{idx}].format must be one of {sorted(VALID_CB_FORMATS)}")
    return (raw, errors) if not errors else (None, errors)


def check_contract(folder: pathlib.Path) -> list[str]:
    """Check required kernel files, forbidden tt-metal 0.8x/host includes, and entry points."""
    errors: list[str] = []
    for name in ("reader.cpp", "writer.cpp", "compute.cpp"):
        path = folder / name
        if not path.is_file():
            errors.append(f"missing {name}")
            continue
        text = path.read_text(errors="replace")
        for pattern, message in FORBIDDEN_INCLUDES:
            if pattern.search(text):
                errors.append(f"{name}: {message}")
        if name in ("reader.cpp", "writer.cpp"):
            if "kernel_main" not in text:
                errors.append(f"{name}: dataflow kernel must define void kernel_main()")
        elif "MAIN" not in text or "NAMESPACE" not in text:
            errors.append(f"{name}: compute kernel must define namespace NAMESPACE {{ void MAIN {{ ... }} }}")
    return errors


def find_compiler() -> str | None:
    """Locate the Tensix RISC-V SFPI C++ cross-compiler (no device required)."""
    explicit = os.environ.get("TT_RISCV_CXX", "").strip()
    if explicit and pathlib.Path(explicit).is_file():
        return explicit
    candidates = (
        "/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++",
        "/opt/tenstorrent/sfpi/compiler/bin/riscv32-unknown-elf-g++",
        "/tenstorrent/tt-metalium/runtime/sfpi/compiler/bin/riscv-tt-elf-g++",
        "/tenstorrent/tt-metalium/runtime/sfpi/compiler/bin/riscv32-unknown-elf-g++",
    )
    for cand in candidates:
        if pathlib.Path(cand).is_file():
            return cand
    for name in ("riscv-tt-elf-g++", "riscv32-unknown-elf-g++"):
        found = shutil.which(name)
        if found:
            return found
    return None


def find_metal_root() -> pathlib.Path | None:
    """Locate the pinned tt-metal v0.63.0 + tt-llk header tree."""
    roots = [
        os.environ.get("TT_METAL_HOME", "").strip(),
        "/tenstorrent/tt-metalium",
        os.environ.get("TT_DOCS_TREE", "").strip(),
    ]
    for raw in roots:
        if not raw:
            continue
        root = pathlib.Path(raw)
        if (root / "tt_metal" / "hw" / "inc").is_dir():
            return root
    return None


def include_dirs(metal_root: pathlib.Path, compiler: str) -> list[pathlib.Path]:
    """Collect existing tt-metal v0.63.0, tt-llk Blackhole, and SFPI include directories."""
    rel_paths = (
        "tt_metal/hw/inc",
        "tt_metal/hw/inc/blackhole",
        "tt_metal/hw/inc/blackhole/blackhole_defines",
        "tt_metal/hw/inc/dataflow_api",
        "tt_metal/hw/ckernels/blackhole/metal/llk_api",
        "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu",
        "tt_metal/hw/ckernels/blackhole/metal/common",
        "tt_metal/hw/ckernels/blackhole/metal/llk_io",
        "tt_metal/include",
        "tt_metal/api",
        "tt_metal/third_party/tt_llk/tt_llk_blackhole/common/inc",
        "tt_metal/third_party/tt_llk/tt_llk_blackhole/llk_lib",
    )
    dirs = [metal_root / rel for rel in rel_paths if (metal_root / rel).is_dir()]
    sfpi_inc = pathlib.Path(compiler).resolve().parents[1] / "include"
    if sfpi_inc.is_dir():
        dirs.append(sfpi_inc)
    return dirs


def write_compile_time_args_header(work: pathlib.Path) -> pathlib.Path:
    """Write a minimal generated compile_time_args.h matching tt-metal JIT prologue for offline compilation."""
    header = work / "compile_time_args.h"
    header.write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#ifndef KERNEL_COMPILE_TIME_ARG_0\n"
        "#define KERNEL_COMPILE_TIME_ARG_0 1u\n"
        "#define KERNEL_COMPILE_TIME_ARG_1 1u\n"
        "#define KERNEL_COMPILE_TIME_ARG_2 1u\n"
        "#define KERNEL_COMPILE_TIME_ARG_3 1u\n"
        "#define KERNEL_COMPILE_TIME_ARG_4 1u\n"
        "#define KERNEL_COMPILE_TIME_ARG_5 1u\n"
        "#endif\n"
    )
    return header


def compile_commands(
    folder: pathlib.Path,
    cfg: dict[str, object],
    compiler: str,
    metal_root: pathlib.Path,
    work: pathlib.Path,
) -> list[tuple[str, list[str]]]:
    """Build offline static cross-compilation commands for BRISC, NCRISC, and TRISC0/1/2."""
    write_compile_time_args_header(work)
    inc_flags = [f"-I{work}", *(f"-isystem{path}" for path in include_dirs(metal_root, compiler))]
    arch_flags = ["-mcpu=tt-bh"] if "riscv-tt-elf" in pathlib.Path(compiler).name else ["-march=rv32im", "-mabi=ilp32"]
    dst_accum = 1 if bool(cfg.get("fp32_dest_acc_en", True)) else 0
    approx = "true" if bool(cfg.get("math_approx_mode", False)) else "false"
    fidelity = FIDELITY_CODE.get(str(cfg.get("math_fidelity", "HiFi4")), 4)
    common = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fno-exceptions",
        "-fno-rtti",
        *arch_flags,
        "-DARCH_BLACKHOLE",
        f"-DDST_ACCUM_MODE={dst_accum}",
        f"-DAPPROX={approx}",
        f"-DMATH_FIDELITY={fidelity}",
        *inc_flags,
        "-c",
    ]
    units: list[tuple[str, list[str]]] = [
        (
            "reader.cpp (BRISC)",
            [
                *common,
                "-DCOMPILE_FOR_BRISC",
                "-DPROCESSOR_INDEX=0",
                str(folder / "reader.cpp"),
                "-o",
                str(work / "brisc.o"),
            ],
        ),
        (
            "writer.cpp (NCRISC)",
            [
                *common,
                "-DCOMPILE_FOR_NCRISC",
                "-DPROCESSOR_INDEX=1",
                str(folder / "writer.cpp"),
                "-o",
                str(work / "ncrisc.o"),
            ],
        ),
    ]
    for role, trisc_id, macro, ns_name in TRISC_ROLES:
        units.append(
            (
                f"compute.cpp ({role})",
                [
                    *common,
                    f"-DCOMPILE_FOR_TRISC={trisc_id}",
                    f"-D{macro}",
                    f"-DNAMESPACE={ns_name}",
                    f"-DMAIN={ns_name}_main()",
                    str(folder / "compute.cpp"),
                    "-o",
                    str(work / f"{role}.o"),
                ],
            )
        )
    return units


def check(task: str, folder: pathlib.Path) -> str:
    """Validate and statically cross-compile a Blackhole submission (blind: no link, no device, no run)."""
    del task
    cfg, cfg_errors = validate_config(folder)
    contract_errors = check_contract(folder)
    preflight = cfg_errors + contract_errors
    if preflight:
        return "build: " + "\n".join(preflight)
    assert cfg is not None
    compiler = find_compiler()
    metal_root = find_metal_root()
    if compiler is None or metal_root is None:
        missing = []
        if compiler is None:
            missing.append("Tensix RISC-V C++ compiler (TT_RISCV_CXX or /opt/tenstorrent/sfpi/compiler/bin)")
        if metal_root is None:
            missing.append("tt-metal v0.63.0 headers (TT_METAL_HOME or /tenstorrent/tt-metalium)")
        return "build: offline cross-compiler unavailable: missing " + " and ".join(missing)
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="tensix_build_check_") as tmp:
        work = pathlib.Path(tmp)
        for label, argv in compile_commands(folder, cfg, compiler, metal_root, work):
            try:
                done = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=BUILD_TIMEOUT)
            except subprocess.TimeoutExpired:
                failures.append(f"{label}: compiler timed out after {BUILD_TIMEOUT} s")
                continue
            if done.returncode != 0:
                diag = extract_errors(done.stderr + "\n" + done.stdout)
                failures.append(f"{label}:\n{diag}")
    return "build: " + "\n".join(failures) if failures else "build ok"


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] != "check":
        print("usage: build_check.py check TASK FOLDER", file=sys.stderr)
        return 64
    result = check(sys.argv[2], pathlib.Path(sys.argv[3]))
    print(result)
    return 0 if result == "build ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
