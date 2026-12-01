# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The data of the E3 graupel task (SPEC.md, e3_graupel): HPCAgent-Bench's icon_graupel_rates atmosphere (its
initializer, preset S: 90 levels x 128 columns, float32) at 8 levels spread over the column, and the bench's numpy
reference on it in float64 (mg/kg/s). Run once where hpcagent_bench imports; host.py reads the two files.

    python agents/softhier/e3_data.py     # writes agents/softhier/e3/graupel_state.f32 and graupel_ref.f32
"""

import pathlib

import numpy as np
from hpcagent_bench.benchmarks.scientific_computing.structured_grids.icon_graupel_rates import (
    icon_graupel_rates as init,
)
from hpcagent_bench.benchmarks.scientific_computing.structured_grids.icon_graupel_rates import (
    icon_graupel_rates_numpy as ref,
)

OUT = pathlib.Path(__file__).resolve().parent / "e3"
#: Levels taken from the 90 (every 11th from 5): cold upper air to the warm surface layer.
LEVELS = (5, 16, 27, 38, 49, 60, 71, 82)
NVEC, KE = 128, 90
#: The physics step (s) and the droplet number (m-3) of the bench manifest.
DT, NC = 30.0, 1.0e8


def main() -> None:
    state = [np.asarray(a, dtype=np.float32)[list(LEVELS), :] for a in init.initialize(NVEC, KE, np.float32)]
    cells = len(LEVELS) * NVEC
    sx2x = np.zeros((6, 6, len(LEVELS), NVEC))
    ref.icon_graupel_rates(*(a.astype(np.float64) for a in state), sx2x, NC, DT)
    OUT.mkdir(exist_ok=True)
    np.stack([a.reshape(cells) for a in state]).astype("<f4").tofile(OUT / "graupel_state.f32")
    sx2x.reshape(36, cells).astype("<f4").tofile(OUT / "graupel_ref.f32")
    nonzero = int((np.abs(sx2x.reshape(36, cells)).max(axis=1) > 0).sum())
    print(f"{cells} cells, {nonzero} of 36 rates nonzero somewhere, max {np.abs(sx2x).max():.4g} mg/kg/s")


if __name__ == "__main__":
    main()
