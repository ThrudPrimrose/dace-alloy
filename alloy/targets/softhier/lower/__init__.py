# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SoftHier code generation for DaCe. Importing the package registers the storages, the schedule, the code
generation target and the SoftHier expansions of DaCe's tile, copy, sync and communication nodes."""

from alloy.flavour import extended_only

extended_only("alloy.targets.softhier.lower")

from alloy.targets.softhier.lower import storage
from alloy.targets.softhier.lower.codegen import target
from alloy.targets.softhier.lower.library import collectives, dma, kernels, redmule, rvv, sync

__all__ = ["collectives", "dma", "kernels", "redmule", "rvv", "storage", "sync", "target"]
