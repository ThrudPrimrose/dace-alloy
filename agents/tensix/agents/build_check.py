# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline build_check for Tenstorrent Blackhole (tt-metal v0.63.0) agent submissions: compile-only, no device.

    python3 build_check.py check TASK FOLDER

Validates ``config.json``, then builds ``reader.cpp`` (BRISC), ``writer.cpp`` (NCRISC) and ``compute.cpp``
(TRISC0/1/2) as tt-metal 0.63's JIT build does on the card: genfiles' generated sources and descriptors, the
firmware wrappers (brisck.cc, ncrisck.cc, trisck.cc), its flags (-Werror included), the Blackhole HAL's includes and
defines; ``-c`` only, no link, no run. Runs in the tt-metal release image (SFPI compiler, ttnn wheel headers) or
with TT_RISCV_CXX and TT_METAL_HOME. On 31 pilot submissions it agrees with the card's own build (12-02).
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

BUILD_TIMEOUT = 180
VALID_FIDELITIES = frozenset({"HiFi4", "HiFi3", "HiFi2", "LoFi"})
FIDELITY_CODE = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
VALID_CB_FORMATS = frozenset({"float32", "bfloat16"})
ERROR_MARKERS = (
    "error:",
    "fatal error:",
    "undefined reference",
    "no matching function",
    "was not declared",
    "not declared",
)


def extract_errors(stderr: str) -> str:
    """Keep concise compiler diagnostic lines for Blackhole kernel builds."""
    found = [line for line in stderr.splitlines() if any(tok in line.lower() for tok in ERROR_MARKERS)]
    return "\n".join(found[:20]) if found else stderr[-2000:]


def extra_cb_errors(extra_cbs: object) -> list[str]:
    """``extra_cbs``: a list of {index 0..31, tiles > 0, format} objects."""
    if not isinstance(extra_cbs, list):
        return ["config.json: extra_cbs must be a list of {index, tiles, format} objects"]
    errors: list[str] = []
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
    return errors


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
    fidelity = raw.get("math_fidelity", "HiFi2")
    if fidelity not in VALID_FIDELITIES:
        errors.append(f"config.json: math_fidelity must be one of {sorted(VALID_FIDELITIES)}, got {fidelity!r}")
    unpack_list = raw.get("unpack_to_dest_fp32", [])
    if not isinstance(unpack_list, list) or not all(isinstance(i, int) and 0 <= i < 32 for i in unpack_list):
        errors.append("config.json: unpack_to_dest_fp32 must be a list of CB indices in 0..31")
    errors += extra_cb_errors(raw.get("extra_cbs", []))
    return (raw, errors) if not errors else (None, errors)


def check_contract(folder: pathlib.Path) -> list[str]:
    """The three kernel files the card's host program builds; everything else is the compiler's to judge."""
    return [f"missing {name}" for name in ("reader.cpp", "writer.cpp", "compute.cpp") if not (folder / name).is_file()]


def find_compiler() -> str | None:
    """Locate the Tensix RISC-V SFPI C++ cross-compiler (no device required): TT_RISCV_CXX, else the tt-metal image's."""
    explicit = os.environ.get("TT_RISCV_CXX", "").strip()
    if explicit and pathlib.Path(explicit).is_file():
        return explicit
    for name in ("riscv32-tt-elf-g++", "riscv-tt-elf-g++"):  # SFPI 6.x (tt-metal 0.63), then later releases
        cand = pathlib.Path("/opt/tenstorrent/sfpi/compiler/bin") / name
        if cand.is_file():
            return str(cand)
        found = shutil.which(name)
        if found:
            return found
    return None


def find_metal_root() -> pathlib.Path | None:
    """The tt-metal v0.63.0 root the JIT build compiles against (TT_METAL_HOME, else the image's ttnn wheel)."""
    roots = [os.environ.get("TT_METAL_HOME", "").strip(), *(str(p) for p in WHEEL_ROOTS)]
    for raw in roots:
        if raw and (pathlib.Path(raw) / "tt_metal" / "hw" / "firmware" / "src" / "tt-1xx").is_dir():
            return pathlib.Path(raw)
    return None


#: Where the tt-metal image's ttnn wheel keeps the device tree (tt_metal/hw, tt_llk) the JIT build reads.
WHEEL_ROOTS = (pathlib.Path("/opt/venv/lib/python3.10/site-packages/ttnn"),)
#: tt-metal 0.63's JIT flags (jit_build/build.cpp JitBuildEnv::init, Blackhole HAL common_flags): -Werror included,
#: so a warning the card's build rejects is rejected here too.
JIT_FLAGS = (
    "-std=c++17", "-flto=auto", "-ffast-math", "-fno-exceptions", "-fno-use-cxa-atexit", "-Wall", "-Werror",
    "-Wno-unknown-pragmas", "-Wno-deprecated-declarations", "-Wno-error=multistatement-macros",
    "-Wno-error=parentheses", "-Wno-error=unused-but-set-variable", "-Wno-unused-variable", "-Wno-unused-function",
    "-mcpu=tt-bh", "-fno-rvtt-sfpu-replay",
)  # fmt: skip
#: JitBuildEnv's include list, then the Blackhole HAL's (llrt/hal/tt-1xx/blackhole/bh_hal.cpp); compute adds llk_api.
ENV_INCLUDES = ("", "ttnn", "ttnn/cpp", "tt_metal", "tt_metal/include", "tt_metal/hw/inc", "tt_metal/hostdevcommon/api",
                "tt_metal/hw/inc/debug", "tt_metal/api/", "tt_metal/api/tt-metalium/")  # fmt: skip
HAL_INCLUDES = ("tt_metal/hw/ckernels/blackhole/metal/common", "tt_metal/hw/ckernels/blackhole/metal/llk_io",
                "tt_metal/hw/inc/blackhole", "tt_metal/hw/inc/blackhole/blackhole_defines", "tt_metal/hw/inc/blackhole/noc",
                "tt_metal/third_party/tt_llk/tt_llk_blackhole/common/inc",
                "tt_metal/third_party/tt_llk/tt_llk_blackhole/llk_lib")  # fmt: skip
COMPUTE_INCLUDES = (
    "tt_metal/hw/ckernels/blackhole/metal/llk_api",
    "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu",
)
#: The device's defines on a Blackhole p150 (jit_build/build_env_manager.cpp: 8 DRAM banks, 140 L1 banks), the
#: environment's, and a kernel build's.
DEVICE_DEFINES = ("NUM_DRAM_BANKS=8", "LOG_BASE_2_OF_NUM_DRAM_BANKS=3", "NUM_L1_BANKS=140", "IS_NOT_POW2_NUM_L1_BANKS=1",
                  "PCIE_NOC_X=19", "PCIE_NOC_Y=24", "TENSIX_FIRMWARE", "LOCAL_MEM_EN=0", "ARCH_BLACKHOLE",
                  "DISPATCH_MESSAGE_ADDR=0", "KERNEL_BUILD")  # fmt: skip
#: Compile-time arguments: host.py gives the reader and writer TensorAccessorArgs (one interleaved-DRAM word per tensor,
#: ArgConfig IsDram = 2) and the compute kernel none.
ACCESSOR_ARGS = ",".join(["2"] * 8)
#: Per processor: label, source, firmware wrapper, opt level, defines, extra includes.
PROCESSORS: tuple[tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("reader.cpp (BRISC)", "reader.cpp", "brisck.cc", "-O2",
     ("PROCESSOR_INDEX=0", "COMPILE_FOR_BRISC", "NOC_INDEX=0", "NOC_MODE=0", f"KERNEL_COMPILE_TIME_ARGS={ACCESSOR_ARGS}"), ()),
    ("writer.cpp (NCRISC)", "writer.cpp", "ncrisck.cc", "-O2",
     ("PROCESSOR_INDEX=1", "COMPILE_FOR_NCRISC", "NOC_INDEX=1", "NOC_MODE=0", f"KERNEL_COMPILE_TIME_ARGS={ACCESSOR_ARGS}"), ()),
    *((f"compute.cpp ({role})", "compute.cpp", "trisck.cc", "-O3",
       (f"PROCESSOR_INDEX={2 + i}", f"UCK_CHLKC_{role.upper()}", f"NAMESPACE=chlkc_{role}", f"COMPILE_FOR_TRISC={i}"),
       COMPUTE_INCLUDES) for i, role in enumerate(("unpack", "math", "pack"))),
)  # fmt: skip
#: DataFormat codes (tt_backend_api_types.hpp): Float32 0, Float16_b 5.
FORMAT_CODE = {"float32": 0, "bfloat16": 5}


#: Default per-task circular-buffer data formats matching host.py's CB plans on the card.
TASK_CB_FORMATS: dict[str, dict[int, str]] = {
    "matmul": {0: "bfloat16", 1: "bfloat16", 16: "float32"},
    "e3_gemm": {0: "bfloat16", 1: "bfloat16", 2: "float32", 16: "float32"},
    "e3_dual_gemm": {0: "bfloat16", 1: "bfloat16", 2: "bfloat16", 16: "float32"},
    "e3_attention": {0: "bfloat16", 1: "bfloat16", 2: "bfloat16", 16: "float32"},
    "e3_graupel": {0: "float32", 16: "float32"},
}


def formats_array(kind: str, name: str, values: list[int]) -> str:
    return f"constexpr {kind} {name}[32] = {{{', '.join(map(str, values))}}};\n"


def genfiles(gen: pathlib.Path, folder: pathlib.Path, cfg: dict[str, object], task: str = "") -> None:
    """What tt-metal 0.63's jit_build/genfiles.cpp writes for the folder's kernels: kernel_includes.hpp (reader,
    writer), chlkc_{unpack,math,pack}.cpp with their prologs, and the compute descriptors from config.json."""
    for name in ("reader", "writer"):
        (gen / name).mkdir()
        (gen / name / "kernel_includes.hpp").write_text(f'#include "{(folder / f"{name}.cpp").resolve()}"\n')
    compute = gen / "compute"
    compute.mkdir()
    for role in ("unpack", "math", "pack"):
        (compute / f"chlkc_{role}.cpp").write_text(
            f'#define TRISC_{role.upper()}\n#include "defines_generated.h"\n#include "{(folder / "compute.cpp").resolve()}"\n'
        )
    (compute / "defines_generated.h").write_text("")
    fmt = [255] * 32  # Invalid: no circular buffer
    plan = TASK_CB_FORMATS.get(task, {0: "float32", 1: "float32", 2: "float32", 16: "float32"})
    for cb, cb_fmt in plan.items():
        fmt[cb] = FORMAT_CODE[cb_fmt]
    extra = cfg.get("extra_cbs", [])
    for item in extra if isinstance(extra, list) else []:
        fmt[int(item["index"])] = FORMAT_CODE[str(item["format"])]
    fp32 = bool(cfg.get("fp32_dest_acc_en", True))
    files = {
        "chlkc_dst_accum_mode.h": f"constexpr bool DST_ACCUM_MODE = {str(fp32).lower()};\n",
        "chlkc_dst_sync_mode.h": "#define DST_SYNC_MODE DstSync::SyncHalf\n",
        "chlkc_math_fidelity.h": f"constexpr std::int32_t MATH_FIDELITY = {FIDELITY_CODE[str(cfg.get('math_fidelity', 'HiFi2'))]};\n",
        "chlkc_math_approx_mode.h": f"constexpr bool APPROX = {str(bool(cfg.get('math_approx_mode', False))).lower()};\n",
        "chlkc_unpack_data_format.h": formats_array("std::int32_t", "unpack_src_format", fmt)
        + formats_array("std::int32_t", "unpack_dst_format", fmt),
        "chlkc_pack_data_format.h": formats_array("unsigned char", "pack_src_format", fmt)
        + formats_array("unsigned char", "pack_dst_format", fmt),
    }
    for role in ("unpack", "pack"):
        files[f"chlkc_{role}_tile_dims.h"] = "".join(
            formats_array("uint8_t", f"{role}_{name}", [value] * 32)
            for name, value in (("tile_num_faces", 4), ("partial_face", 0), ("tile_face_r_dim", 16),
                                ("narrow_tile", 0), ("tile_r_dim", 32), ("tile_c_dim", 32))
        ) + formats_array("uint16_t", f"{role}_tile_size", [4096 if v == 0 else 2048 for v in fmt])  # fmt: skip
    for name, text in files.items():  # the kernel's generated folder, which every processor's build reads (..)
        for target in ("reader", "writer", "compute"):
            (gen / target / name).write_text("#pragma once\n#include <cstdint>\n" + text)


def compile_commands(
    folder: pathlib.Path,
    cfg: dict[str, object],
    compiler: str,
    metal_root: pathlib.Path,
    work: pathlib.Path,
    task: str = "",
) -> list[tuple[str, pathlib.Path, list[str]]]:
    """tt-metal 0.63's kernel compile lines for BRISC, NCRISC and TRISC0/1/2 (no link, no device, no run): label, the
    directory it runs in, argv."""
    genfiles(work, folder, cfg, task=task)
    firmware = metal_root / "tt_metal/hw/firmware/src/tt-1xx"
    units = []
    for label, source, wrapper, opt, defines, extra in PROCESSORS:
        gen = work / ("compute" if source == "compute.cpp" else source.removesuffix(".cpp"))
        cwd = gen / label.split("(")[1].rstrip(")").lower()
        cwd.mkdir()
        includes = [
            ".",
            "..",
            *(f"{metal_root}/{rel}" for rel in (*ENV_INCLUDES, *HAL_INCLUDES, *extra)),
            str(firmware),
        ]
        if source == "compute.cpp":  # the SFPI compiler's own headers (lltt.h, sfpi.h), as the JIT adds for compute
            includes.append(str(pathlib.Path(compiler).resolve().parents[2] / "include"))  # <sfpi>/compiler/bin/g++
        flags = [*JIT_FLAGS, *([] if source == "compute.cpp" else ["-fno-tree-loop-distribute-patterns"])]
        argv = [compiler, opt, *flags, *(f"-I{i}" for i in includes), "-c", "-o", "kernel.o", str(firmware / wrapper),
                *(f"-D{d}" for d in (*DEVICE_DEFINES, *defines))]  # fmt: skip
        units.append((label, cwd, argv))
    return units


def check(task: str, folder: pathlib.Path) -> str:
    """Validate and statically cross-compile a Blackhole submission (blind: no link, no device, no run)."""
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
        for label, cwd, argv in compile_commands(folder, cfg, compiler, metal_root, work, task=task):
            try:
                done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False, timeout=BUILD_TIMEOUT)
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
