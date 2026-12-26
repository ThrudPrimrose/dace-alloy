# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The two DaCe extras: without a DaCe the error names both, and on spcl's DaCe a feature of DaCe extended names its
extra."""

import subprocess
import sys

import pytest

#: Reports only ``installed`` of the two DaCe distributions as installed, then imports a module.
IMPORT = """
from importlib import metadata
real = metadata.distribution
def distribution(name):
    if name not in ("dace", "dace-extended"):
        return real(name)
    if name not in {installed}:
        raise metadata.PackageNotFoundError(name)
metadata.distribution = distribution
import {module}
"""


def import_error(module: str, installed: tuple[str, ...]) -> str:
    code = IMPORT.format(installed=installed, module=module)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert run.returncode != 0, f"{module} imported"
    return run.stderr.splitlines()[-1]


@pytest.mark.parametrize("module", ["alloy.api", "alloy.isa.layouts"])
def test_without_a_dace_the_error_names_both_extras(module: str) -> None:
    error = import_error(module, ())

    assert error.startswith(f"ImportError: {module} needs DaCe")
    assert "dace-alloy[dace-extended]" in error and "dace-alloy[dace]" in error


@pytest.mark.parametrize("module", ["alloy.api", "alloy.report", "alloy.tilelower", "alloy.targets.softhier.lower"])
def test_on_spcl_dace_a_feature_of_dace_extended_names_its_extra(module: str) -> None:
    error = import_error(module, ("dace",))

    assert "ExtendedOnlyError" in error and "install `dace-alloy[dace-extended]` instead" in error


def test_two_dace_distributions_in_one_environment_are_an_error() -> None:
    assert "are both installed" in import_error("alloy.api", ("dace", "dace-extended"))
