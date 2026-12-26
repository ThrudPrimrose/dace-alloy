# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The process's one OpenMP runtime: where its shared object is, what it exports, and whether an object file's
OpenMP calls resolve against it. gcc emits ``GOMP_*`` calls, clang/icx/nvc emit ``__kmpc_*``; LLVM libomp and NVHPC
libnvomp export both, gcc's libgomp only its own."""

import functools
import os
import pathlib
import re
import shutil
import subprocess

from alloy.configuration_matrix import Matrix

#: Undefined symbols that belong to an OpenMP runtime.
OPENMP_SYMBOL = re.compile(r"^(GOMP_|__kmpc_|omp_|kmp_|__kmp_)")


@functools.lru_cache(maxsize=None, typed=True)
def driver_path_of(found: str, soname: str) -> pathlib.Path | None:
    query = subprocess.run(
        [found, f"-print-file-name=lib{soname}.so"], capture_output=True, text=True, check=False, timeout=60
    )
    named = pathlib.Path(query.stdout.strip())
    if query.returncode == 0 and named.is_absolute() and named.is_file():
        return named
    beside = pathlib.Path(found).resolve().parent.parent / "lib" / f"lib{soname}.so"
    return beside if beside.is_file() else None


def driver_path(executable: str, soname: str) -> pathlib.Path | None:
    """``lib<soname>.so`` as the driver resolves it: ``-print-file-name``, else ``../lib`` beside its ``bin`` (nvc)."""
    found = shutil.which(executable)
    return None if found is None else driver_path_of(found, soname)


@functools.lru_cache(maxsize=None, typed=True)
def find_library(soname: str, executables: tuple[str, ...]) -> pathlib.Path | None:
    """The first ``lib<soname>.so`` any of ``executables`` resolves, in order, else the first in ``LIBRARY_PATH`` and
    then in the linker's default folders, which every driver's link searches but clang's ``-print-file-name`` does
    not."""
    for executable in executables:
        if (path := driver_path(executable, soname)) is not None:
            return path
    for folder in (*filter(None, os.environ.get("LIBRARY_PATH", "").split(os.pathsep)), *linker_search_dirs()):
        if (path := pathlib.Path(folder) / f"lib{soname}.so").is_file():
            return path
    return None


@functools.lru_cache(maxsize=1, typed=True)
def linker_search_dirs() -> tuple[str, ...]:
    """The folders the system linker searches by default (``ld --verbose``): ``/usr/local/lib`` among them, which
    no driver's ``-print-file-name`` reports."""
    try:
        listing = subprocess.run(["ld", "--verbose"], capture_output=True, text=True, check=False, timeout=60).stdout
    except FileNotFoundError:
        return ()
    return tuple(folder.lstrip("=") for folder in re.findall(r'SEARCH_DIR\("([^"]+)"\)', listing))


def symbols(path: pathlib.Path, *args: str) -> frozenset[str]:
    out = subprocess.run(["nm", *args, str(path)], capture_output=True, text=True, check=True).stdout
    # a versioned export reads ``GOMP_parallel@@GOMP_4.0``; the object asks for the bare name
    return frozenset(line.split()[-1].split("@")[0] for line in out.splitlines() if line.strip())


@functools.lru_cache(maxsize=None, typed=True)
def exported(library: pathlib.Path) -> frozenset[str]:
    """Dynamic symbols ``library`` defines."""
    return symbols(library, "-D", "--defined-only")


def openmp_needs(obj: pathlib.Path) -> frozenset[str]:
    """The OpenMP runtime symbols ``obj`` leaves undefined."""
    return frozenset(s for s in symbols(obj, "-u") if OPENMP_SYMBOL.match(s))


def link_flags(library: pathlib.Path, soname: str) -> list[str]:
    """Link ``library`` and find it again at load time; the rpath is a DT_RUNPATH, which ``LD_LIBRARY_PATH`` beats (a
    DT_RPATH would load this runtime beside the one the grading process runs on, the second pinned to one core)."""
    return [f"-L{library.parent}", f"-l{soname}", f"-Wl,-rpath,{library.parent}", "-Wl,--enable-new-dtags"]


def resolve(soname: str, compiler_executables: list[str]) -> pathlib.Path:
    """``lib<soname>.so`` as the matrix's compilers find it; the runtime is mandatory, so a miss raises."""
    library = find_library(soname, tuple(compiler_executables))
    if library is None:
        raise LookupError(f"no compiler in the matrix resolves lib{soname}.so")
    return library


def default_library(matrix: Matrix, name: str = "") -> pathlib.Path:
    """The shared object of OpenMP runtime ``name`` (the matrix's default when empty), as its compilers resolve it."""
    soname = matrix.openmp_runtimes[name or matrix.defaults.openmp_runtime]
    return resolve(soname, [exe for comp in matrix.compilers.values() for exe in comp.executables.values()])


@functools.lru_cache(maxsize=64, typed=True)
def compiler_banner(path: str, stamp: tuple[str, int, int, int]) -> str:
    """``path``'s banner; ``stamp`` (its target's real path, inode, size and mtime) keys the cache, so a compiler
    replaced in place is asked again."""
    banner = subprocess.run([path, "--version"], capture_output=True, text=True, check=False)
    return f"{path} {banner.stdout}"


def compiler_version(executable: str) -> str:
    """Where ``executable`` resolves and the banner it prints; empty when it is absent, which changes the sweep too."""
    path = shutil.which(executable)
    if path is None:
        return ""
    st = os.stat(path)
    return compiler_banner(path, (os.path.realpath(path), st.st_ino, st.st_size, st.st_mtime_ns))
