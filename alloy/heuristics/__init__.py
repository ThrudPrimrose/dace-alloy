# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Defaults Alloy picks without timing, shared by its speculative mode, DaCe's automatic backend and NestForge."""

from alloy.flavour import extended_only

extended_only("alloy.heuristics")
