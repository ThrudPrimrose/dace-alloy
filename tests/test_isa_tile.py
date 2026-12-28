# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""the tile ISA. A CPU answers a GEMM tile with the FMA fallback (no AMX or SME on the evaluated CPUs), checked
against an f64 reference, and refuses a tile type it has no instruction for."""

import importlib.util
import pathlib
import re
import shutil
import subprocess
from dataclasses import replace

import pytest

from alloy.isa import tile
from alloy.isa.__main__ import main
from alloy.isa.ask import Combined, ask_all
from alloy.isa.table import load
from alloy.isa.validate import emulated, host_can_run
from helpers import EXAMPLES


@pytest.mark.parametrize(("m", "n", "k", "in_type", "acc_type"), [(64, 64, 64, "f32", "f32"), (13, 7, 5, "f64", "f64"),
                                                                    (64, 32, 64, "f32", "f64")])  # fmt: skip
def test_a_cpu_tile_runs_the_fallback_and_matches_the_reference(
    m: int, n: int, k: int, in_type: str, acc_type: str
) -> None:
    sut = tile.verify(tile.plan("cpu", m, n, k, in_type, acc_type))

    assert sut.verified == "run", sut.detail
    assert f"alloy_mma_{in_type}_{acc_type}(M, N, K" in sut.program
    assert "no swizzle" in sut.layout and sut.descriptors == {
        "build": "cc -O3 -march=native -std=c11 tile.c -o tile -lm"
    }
    assert '#include "alloy' not in sut.program and f"ALLOY_MMA(alloy_mma_{in_type}_{acc_type}," in sut.program


def test_a_cpu_tile_of_half_precision_is_refused_with_the_types_it_takes() -> None:
    with pytest.raises(KeyError, match="--in f32 --acc f32.*no AMX or SME"):
        tile.plan("cpu", 64, 64, 64, "f16", "f32")


def test_an_unknown_target_and_an_empty_extent_are_refused() -> None:
    with pytest.raises(KeyError, match="tile targets"):
        tile.plan("sm80", 64, 64, 64, "f16", "f32")
    with pytest.raises(KeyError, match="positive extents"):
        tile.plan("cpu", 0, 64, 64, "f32", "f32")


def test_an_sm90_plan_loads_with_tma_into_128b_swizzled_tiles_and_runs_four_wgmma_per_k_block() -> None:
    sut = tile.plan("sm90", 128, 128, 128, "f16", "f32")

    assert sut.descriptors["tile"].startswith("alloy_gemm_128x128<ALLOY_F16>")
    assert "SWIZZLE_128B" in sut.descriptors["tensor map"] and "compute_90a" in sut.descriptors["build"]
    assert any("4 x wgmma.mma_async.m64n128k16.f32.f16.f16" in step for step in sut.steps)
    assert "alloy_make_tmap<ALLOY_F16>(&ta, dA, M, K, 128)" in sut.program


@pytest.mark.parametrize("target", tile.CDNA)
def test_a_cdna_plan_swizzles_lds_runs_eight_mfma_per_k_block_and_builds_for_its_own_arch(target: str) -> None:
    sut = tile.plan(target, 64, 128, 64, "f16", "f32")

    assert sut.target == target and sut.descriptors["build"] == f"hipcc --offload-arch={target} -O2 tile.hip -o tile"
    assert "chunk ^ (row % 8)" in sut.layout
    assert any("8 x v_mfma_f32_32x32x8_f16" in step for step in sut.steps)
    assert "alloy_gemm_64x64<ALLOY_F16><<<dim3(N / 64, M / 64), 256>>>" in sut.program


@pytest.mark.parametrize(("target", "shape", "types", "reason"), [
    ("sm90", (64, 64, 100), ("f16", "f32"), "K x 2 bytes a multiple of 16"),
    ("gfx942", (32, 64, 64), ("f16", "f32"), "64x64 blocks"),
    ("gfx942", (64, 64, 64), ("f32", "f32"), "--in f16 --acc f32"),
    ("gfx90a", (64, 64, 64), ("f32", "f32"), "--in f16 --acc f32"),
])  # fmt: skip
def test_a_gpu_tile_the_kernels_do_not_cover_is_refused_with_what_they_take(
    target: str, shape: tuple[int, int, int], types: tuple[str, str], reason: str
) -> None:
    with pytest.raises(KeyError, match=reason):
        tile.plan(target, *shape, *types)


@pytest.mark.cuda
@pytest.mark.parametrize("in_type", [t for t, _ in tile.TYPES["sm90"]])
def test_the_sm90_program_of_each_input_type_compiles_for_sm90a(in_type: str) -> None:
    sut = tile.verify(tile.plan("sm90", 128, 128, 2 * tile.k_block(in_type), in_type, "f32"))

    assert sut.verified in ("compiled", "run"), sut.detail


@pytest.mark.hip
@pytest.mark.parametrize(("target", "in_type", "acc_type"), [(t, i, a) for t in tile.CDNA for i, a in tile.TYPES[t]])
def test_the_cdna_program_of_each_input_type_compiles_for_its_arch(target: str, in_type: str, acc_type: str) -> None:
    sut = tile.verify(tile.plan(target, 64, 64, 2 * tile.k_block(in_type), in_type, acc_type))

    assert sut.verified in ("compiled", "run"), sut.detail
    assert target in sut.detail or sut.verified == "run"


@pytest.mark.aarch64
@pytest.mark.clang
@pytest.mark.parametrize(("dtype", "bits"), [("f32", "32"), ("f64", "64")])
def test_an_sme_tile_runs_under_qemu_where_it_can_and_compiles_everywhere_else(dtype: str, bits: str) -> None:
    """No evaluated CPU has SME: CI runs the FMOPA tile under qemu (-cpu max,sme=on), a box without qemu compiles it.
    f64 accumulates in za0.d (SME_F64F64)."""
    sut = tile.verify(tile.plan("sme", 70, 33, 9, dtype, dtype))

    expected = "run" if (shutil.which("qemu-aarch64") or shutil.which("qemu-aarch64-static")) else "compiled"
    assert sut.verified == expected, sut.detail
    assert any(f"svmopa_za{bits}_{dtype}_m" in step for step in sut.steps)


@pytest.mark.parametrize("arch", tile.CDNA)
def test_an_amd_gpu_is_the_tile_target_of_its_own_arch_and_its_program_builds_for_it(
    arch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        out = f"{arch}\n" if pathlib.Path(argv[0]).name == "amdgpu-arch" else ""  # PATH or the ROCm llvm bin
        if argv[0] == "nvidia-smi":
            raise FileNotFoundError(argv[0])
        return subprocess.CompletedProcess(argv, 1 if argv[0] == "hipcc" else 0, out, "stopped after the build line")

    monkeypatch.setattr(subprocess, "run", run)

    assert tile.native_gpu() == arch
    sut = tile.verify(tile.plan(arch, 64, 64, 64, "f16", "f32"))

    (hipcc,) = [argv for argv in calls if argv[0] == "hipcc"]
    assert f"--offload-arch={arch}" in hipcc and "-c" not in hipcc  # this machine has the GPU: built to run
    assert sut.verified == "failed" and "stopped after the build line" in sut.detail


@pytest.mark.parametrize(("target", "in_type", "instruction", "k_per_block"), [
    ("gfx90a", "bf16", "8 x v_mfma_f32_32x32x8_bf16", 64),
    ("gfx942", "bf16", "8 x v_mfma_f32_32x32x8_bf16", 64),
    ("gfx942", "e4m3", "8 x v_mfma_f32_32x32x16_fp8_fp8", 128),
    ("gfx942", "e5m2", "8 x v_mfma_f32_32x32x16_bf8_bf8", 128),
    ("sm90", "bf16", "4 x wgmma.mma_async.m64n64k16.f32.bf16.bf16", 64),
    ("sm90", "e4m3", "4 x wgmma.mma_async.m64n64k32.f32.e4m3.e4m3", 128),
    ("sm90", "e5m2", "4 x wgmma.mma_async.m64n64k32.f32.e5m2.e5m2", 128),
])  # fmt: skip
def test_a_gpu_tile_of_each_input_type_runs_its_instruction_over_a_k_block_of_128_bytes(
    target: str, in_type: str, instruction: str, k_per_block: int
) -> None:
    sut = tile.plan(target, 64, 64, 2 * k_per_block, in_type, "f32")

    assert tile.k_block(in_type) == k_per_block
    assert any(instruction in step for step in sut.steps)
    assert any(f"2 K blocks of {k_per_block} ({in_type}, 128 bytes of a row)" in step for step in sut.steps)
    assert f"<{tile.ELEM[in_type]}>" in sut.descriptors["tile"]


@pytest.mark.parametrize(("target", "in_type", "encoding"), [
    ("gfx942", "e4m3", "E4M3FNUZ (__hip_fp8_e4m3_fnuz): 4 exponent bits, 3 mantissa bits, bias 8"),
    ("gfx942", "e5m2", "E5M2FNUZ (__hip_fp8_e5m2_fnuz): 5 exponent bits, 2 mantissa bits, bias 16"),
    ("sm90", "e4m3", "OCP E4M3 (__nv_fp8_e4m3): 4 exponent bits, 3 mantissa bits, bias 7"),
    ("sm90", "e5m2", "OCP E5M2 (__nv_fp8_e5m2): 5 exponent bits, 2 mantissa bits, bias 15"),
])  # fmt: skip
def test_an_fp8_tile_names_the_encoding_its_target_reads_and_its_program_encodes_by_it(
    target: str, in_type: str, encoding: str
) -> None:
    sut = tile.plan(target, 64, 64, 128, in_type, "f32")

    assert sut.descriptors["type"] == f"{in_type} is {encoding}"
    bias = encoding.rsplit(" ", 1)[1]
    assert f"(unsigned)(exponent - 1 + {bias})" in sut.program
    assert "BYTES = 1" in sut.program


def test_gfx90a_takes_f16_bf16_and_f64_and_refuses_fp8_with_what_it_takes() -> None:
    assert tile.TYPES["gfx90a"] == (("f16", "f32"), ("bf16", "f32"), ("f16", "f16"), ("f64", "f64"))
    with pytest.raises(
        KeyError,
        match="gfx90a tiles take --in f16 --acc f32, --in bf16 --acc f32, --in f16 --acc f16, --in f64 --acc f64",
    ):
        tile.plan("gfx90a", 64, 64, 128, "e4m3", "f32")


def test_an_fp8_tile_needs_k_in_blocks_of_128() -> None:
    with pytest.raises(KeyError, match="K a multiple of 128 for e4m3; got 64x64x64"):
        tile.plan("gfx942", 64, 64, 64, "e4m3", "f32")


@pytest.mark.parametrize(("target", "starts_as_c"), [
    ("sm90", "d[4 * i + 0] = alloy_c_at(C, M, N, r, c)"),
    ("gfx942", "acc[g] = static_cast<float>(C[static_cast<size_t>(m0 + 32 * wm"),  # 64-bit row offset, C f32 or f16
])  # fmt: skip
def test_a_gpu_tile_program_feeds_a_nonzero_c_and_checks_a_times_b_plus_c(target: str, starts_as_c: str) -> None:
    sut = tile.plan(target, 64, 64, 64, "f16", "f32")

    assert "hC[i] = fC[i] = (float)((i % 5) - 2);" in sut.program
    assert "Memcpy(dC, hC, sizeof(float) * M * N" in sut.program
    assert "double want = fC[i * N + j];" in sut.program
    assert starts_as_c in (tile.HERE / tile.GPU_HEADER[target]).read_text()
    assert "load its" in sut.steps[0] and "D = A x B + C" in sut.steps[0]


def test_a_tile_program_that_stops_before_its_comparison_reports_why_not_a_relative_error() -> None:
    launch = subprocess.CompletedProcess(["tile"], 2, "launch failed\n", "")
    above = subprocess.CompletedProcess(["tile"], 1, "3.000e-01\n", "")

    status, detail = tile.outcome(launch)

    assert status == "failed" and "launch failed" in detail and "relative error" not in detail
    assert tile.outcome(above) == ("failed", "relative error 3.000e-01 against the f64 reference")


@pytest.mark.parametrize(("verified", "code"), [("run", 0), ("compiled", 0), ("failed", 3), ("unverified", 3)])
def test_the_tile_command_exits_0_for_a_program_that_compiled_for_a_device_this_host_lacks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], verified: str, code: int
) -> None:
    monkeypatch.setattr(tile, "verify", lambda found: replace(found, verified=verified, detail="stub"))

    assert main(["tile", "sm90", "gemm", "128", "128", "64", "--in", "f16", "--acc", "f32"]) == code
    assert f"check: {verified} (stub)" in capsys.readouterr().out


@pytest.mark.parametrize("isa", tile.SIMD)
@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_a_vector_isa_tile_is_the_row_wise_fma_in_its_own_intrinsics_and_runs_where_the_host_can(
    isa: str, dtype: str
) -> None:
    """avx2, avx512, neon, and sve answer an mma with 4 rows of C x one vector, spelled from the table's entries."""
    table = load()
    sut = tile.verify(tile.plan(isa, 64, 64, 64, dtype, dtype))

    runs = host_can_run(isa, dtype) or emulated(isa) is not None
    assert sut.verified == ("run" if runs else "unverified"), sut.detail
    for op in ("load", "broadcast", "fma", "store"):
        assert table.entry(isa, op, dtype).intrinsic in sut.program


def test_a_vector_isa_tile_off_its_blocks_is_refused_with_the_nearest_and_sve_takes_any_n() -> None:
    with pytest.raises(KeyError, match="nearest 64x112x64"):
        tile.plan("avx512", 64, 100, 64, "f32", "f32")

    sut = tile.verify(tile.plan("sve", 8, 33, 9, "f64", "f64"))

    assert sut.verified == ("run" if host_can_run("sve", "f64") or emulated("sve") else "unverified"), sut.detail


@pytest.mark.parametrize("target", tile.CDNA)
def test_an_f64_cdna_tile_accumulates_in_f64_with_the_f64_mfma_over_blocks_of_16(target: str) -> None:
    sut = tile.plan(target, 64, 128, 32, "f64", "f64")

    assert tile.k_block("f64") == 16 and sut.acc_type == "f64"
    assert any("v_mfma_f64_16x16x4f64" in step for step in sut.steps)
    assert "alloy_gemm_64x64_f64<<<dim3(N / 64, M / 64), 256>>>" in sut.program
    assert "alloy_mfma<" not in sut.program and "TOLERANCE" not in sut.program


@pytest.mark.cuda
@pytest.mark.parametrize("in_type", ["f16", "e4m3"])
def test_the_sm90_tma_store_and_a_partial_gemm_compile_and_run_where_there_is_a_gh200(in_type: str) -> None:
    """A partial tile: the grid rounds up, TMA zero-fills the boxes past the edge, C is guarded."""
    store = tile.verify(tile.tma_store_plan(in_type))
    gemm = tile.verify(tile.plan("sm90", 100, 72, 2 * tile.k_block(in_type), in_type, "f32"))

    assert store.verified in ("compiled", "run") and gemm.verified in ("compiled", "run"), (store.detail, gemm.detail)
    assert any("partial tiles" in step for step in gemm.steps)


@pytest.mark.cuda
@pytest.mark.parametrize("in_type", ["f16", "bf16"])
@pytest.mark.parametrize(("m", "n", "k", "stages"), [(64, 64, 128, 1), (130, 200, 64, 1), (192, 128, 256, 2)])
def test_an_sm90_gemm_with_b_as_k_rows_of_n_compiles_and_matches_the_reference_where_there_is_a_gh200(
    in_type: str, m: int, n: int, k: int, stages: int
) -> None:
    """Both kernels (n64, n128), partial N and M boxes, and the two-stage kernel, with wgmma's transpose-B form."""
    sut = tile.verify(tile.gpu_plan("sm90", m, n, k, in_type, "f32", stages=stages, b_rows=True))

    assert sut.verified in ("compiled", "run"), sut.detail
    assert "fB[p * N + j]" in sut.program


def test_b_as_k_rows_of_n_is_refused_for_fp8() -> None:
    with pytest.raises(KeyError, match="hold Bt"):
        tile.plan("sm90", 64, 64, 128, "e4m3", "f32", b_rows=True)
    with pytest.raises(KeyError, match="hold Bt"):
        tile.plan("gfx942", 64, 64, 128, "e4m3", "f32", b_rows=True)


@pytest.mark.parametrize(("m", "n", "block"), [
    (64, 64, (64, 64)), (128, 128, (128, 128)), (100, 72, (128, 128)), (192, 192, (64, 64)),
])  # fmt: skip
def test_sm90_ranks_its_kernels_by_padding_then_wgmma_issued(m: int, n: int, block: tuple[int, int]) -> None:
    sut = tile.ranked("sm90", m, n, 64, "f16")

    assert sut[0].block == block and tile.gpu_block("sm90", m, n, 64, "f16") == block
    assert sut[0].padding <= sut[1].padding


@pytest.mark.parametrize("in_type", ["f16", "bf16"])
def test_a_cdna_2_byte_tile_splits_each_lds_chunk_with_a_shuffle_not_a_bit_cast_of_its_halves(in_type: str) -> None:
    """CDNA 2-byte tiles split each LDS chunk with an 8-lane shuffle rather than bit-casting 8-byte halves to half4."""
    sut = tile.plan("gfx942", 64, 64, 64, in_type, "f32")

    assert "__builtin_shufflevector(" in sut.program
    assert not re.search(r"__builtin_bit_cast\(alloy_(half|short)4,", sut.program)


def test_an_mi300a_whose_amdgpu_arch_is_off_path_is_still_found(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """native_gpu locates amdgpu-arch in ROCM_LLVM_BIN even when that directory is not on PATH."""
    fake = tmp_path / "amdgpu-arch"
    fake.write_text("#!/bin/sh\necho gfx942\n")
    fake.chmod(0o755)
    monkeypatch.setattr(tile, "ROCM_LLVM_BIN", tmp_path)
    monkeypatch.setenv("PATH", "/nonexistent")

    assert tile.native_gpu() == "gfx942"


def test_an_f16_hip_matrix_lookup_reads_b_as_k_by_n_and_writes_an_f16_d(capsys: pytest.CaptureFixture[str]) -> None:
    """An f16 HIP matrix lookup serves a kernel that reads B as K x N row-major and writes f16 output."""
    main(["lookup", "hip", "mma", "f16"])

    out = capsys.readouterr().out
    assert "alloy_gemm_64x64<ALLOY_F16, true, _Float16><<<" in out
    assert "fB[p * N + j]" in out and "_Float16* dC;" in out
    assert not re.search(r"__builtin_bit_cast\(alloy_(half|short)4,", out)


@pytest.mark.hip
@pytest.mark.parametrize(("in_type", "acc_type", "stages"), [("f16", "f16", 1), ("bf16", "f32", 2), ("f16", "f16", 2)])
def test_a_cdna_gemm_with_b_as_k_rows_of_n_compiles_and_matches_the_reference_where_there_is_an_mi300a(
    in_type: str, acc_type: str, stages: int
) -> None:
    """B as K x N gathered from LDS rows, in both kernels, with an f32 or an f16 C and D."""
    sut = tile.verify(tile.gpu_plan("gfx942", 64, 128, 128, in_type, acc_type, stages=stages, b_rows=True))

    assert sut.verified in ("compiled", "run"), sut.detail
    assert "fB[p * N + j]" in sut.program


@pytest.mark.parametrize(("target", "units", "spelled"), [("sm90", ("tma", "warpgroup"), "wgmma.mma_async.m64n64k16"),
                                                          ("gfx942", ("lds", "mfma"), "v_mfma_f32_32x32x8_f16")])  # fmt: skip
def test_tile_isa_example_answers_the_blocked_gemm_copy_and_mma_as_one_kernel(
    target: str, units: tuple[str, str], spelled: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """examples/tile_isa.py: the load_a copy and the mma of examples/blocked_gemm.py, read from their memlets, are
    one feasible kernel whose copy fills the mma's A."""
    monkeypatch.syspath_prepend(str(EXAMPLES))  # tile_isa imports blocked_gemm
    spec = importlib.util.spec_from_file_location("tile_isa", EXAMPLES / "tile_isa.py")
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    sut = ask_all(example.requests(example.blocked_gemm(**example.SHAPE), target), verify=False)

    assert isinstance(sut, Combined) and sut.feeds == ("copy 0 fills a of mma 1",)
    assert tuple(a.unit for a in sut.answers) == units
    assert any(spelled in step.spelling for step in sut.answers[1].steps)


# Reproducer: the check of a tile of 10^6 elements overflowed the stack, so Alloy refused it (whole-repository review)
def test_a_large_cpu_tile_passes_its_check() -> None:
    sut = tile.verify(tile.plan("cpu", 1200, 1200, 1, "f32", "f32"))

    assert sut.verified == "run", sut.detail
