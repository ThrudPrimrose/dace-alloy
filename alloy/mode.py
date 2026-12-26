# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What Alloy does with a program: the modes of :func:`alloy.api.generate`."""

import enum


class Mode(enum.StrEnum):
    #: Candidates verified and timed; variants ranked by time.
    PROFILE = "profile"
    #: Candidates verified without timing. Picked from the builds' reports and outputs.
    SPECULATIVE = "speculative"
    #: Candidates verified only: a caller that times elsewhere; the rank is sweep order.
    VERIFIED = "verified"
    #: Each scope's reference build alone (the default rendering at the compiler's defaults), verified without a sweep.
    #: It is the default the other modes start from, as a ``best/`` an agent can edit.
    REFERENCE = "reference"
