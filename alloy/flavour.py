# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which DaCe is installed. Alloy installs none by itself: the extra ``dace`` brings spcl's DaCe, the extra
``dace-extended`` DaCe extended, never both. The ISA layer (:mod:`alloy.isa`) and the C frontend run on either.
Building programs and lowering tiles use modules that only DaCe extended has (the CPF renderer, the tile nodes, array
placement). They call :func:`extended_only` before they import DaCe, so spcl's DaCe gets one error that names the
extra."""

from importlib import metadata

__all__ = ["ExtendedOnlyError", "extended_only", "require_dace"]


class ExtendedOnlyError(ImportError):
    """A feature that needs DaCe extended ran on spcl's DaCe."""


def installed(distribution: str) -> bool:
    try:
        metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return False
    return True


def require_dace(feature: str) -> None:
    """Raises :class:`ImportError` unless exactly one DaCe is installed. The error names both extras."""
    if installed("dace-extended") and installed("dace"):
        raise ImportError(
            f"{feature}: `dace` and `dace-extended` are both installed and overwrite each other's files: uninstall both, "
            "then install `dace-alloy[dace-extended]` or `dace-alloy[dace]`"
        )
    if not installed("dace-extended") and not installed("dace"):
        raise ImportError(
            f"{feature} needs DaCe, and Alloy installs none by itself: install `dace-alloy[dace-extended]` (all "
            "features) or `dace-alloy[dace]` (spcl's DaCe: the ISA lookup and the C frontend)"
        )


def extended_only(feature: str) -> None:
    """Raises :class:`ExtendedOnlyError` naming ``feature`` on spcl's DaCe, and :class:`ImportError` without DaCe."""
    require_dace(feature)
    if not installed("dace-extended"):
        raise ExtendedOnlyError(
            f"{feature} needs DaCe extended, but spcl's DaCe is installed: install `dace-alloy[dace-extended]` instead "
            "of `dace-alloy[dace]`"
        )
