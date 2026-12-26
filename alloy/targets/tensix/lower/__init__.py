# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tensix tile programs from Alloy's checked rows: DaCe's tile nodes as row calls (:mod:`alloy.targets.tensix.lower.backend`), a
vectorized map or reduce split into reader, compute and writer kernels under the eval contract v2
(:mod:`alloy.targets.tensix.lower.split`), the eval tasks' programs (:mod:`alloy.targets.tensix.lower.tasks`), checked on ttsim by
:mod:`alloy.targets.tensix.lower.ttsim`."""

from alloy.flavour import extended_only

extended_only("alloy.targets.tensix.lower")
