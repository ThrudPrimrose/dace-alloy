# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ttsim host's compute config gives one unpack mode per circular buffer of the tt-metal it runs on."""

import enum
import types

from alloy.targets.tensix.lower import ttsim_host


class Mode(enum.Enum):
    Default = 0
    UnpackToDestFp32 = 1


CONFIG = {"fp32_dest_acc_en": True, "math_approx_mode": False, "math_fidelity": "HiFi4", "unpack_to_dest_fp32": [2]}


def ttnn_module(top_level_mode: bool) -> types.ModuleType:
    """A stand-in ttnn: 0.8x binds UnpackToDestMode at the top, 0.6x only in the program-descriptor module."""
    module = types.ModuleType("ttnn")
    names: dict[str, object] = {
        "ComputeConfigDescriptor": types.SimpleNamespace,
        "MathFidelity": types.SimpleNamespace(HiFi4="HiFi4"),
        "_ttnn": types.SimpleNamespace(program_descriptor=types.SimpleNamespace(UnpackToDestMode=Mode)),
    }
    if top_level_mode:
        names["UnpackToDestMode"] = Mode
    module.__dict__.update(names)
    return module


def test_tt_metal_06_gets_32_unpack_modes() -> None:
    # reproducer: ttsim 0.63 accepted 64 modes and aborted later with "unpack_to_dest_mode vector must have 32 elements"
    config = ttsim_host.compute_descriptor(ttnn_module(top_level_mode=False), CONFIG)
    assert len(config.unpack_to_dest_mode) == 32
    assert config.unpack_to_dest_mode[2] is Mode.UnpackToDestFp32
    assert config.unpack_to_dest_mode.count(Mode.UnpackToDestFp32) == 1


def test_tt_metal_08_gets_64_unpack_modes() -> None:
    config = ttsim_host.compute_descriptor(ttnn_module(top_level_mode=True), CONFIG)
    assert len(config.unpack_to_dest_mode) == 64
    assert config.unpack_to_dest_mode[2] is Mode.UnpackToDestFp32
