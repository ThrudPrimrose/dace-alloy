#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Inside the tt-metal v0.63.0 image (its sfpi), with /sim holding libttsim.so (ttsim063_shim) and real.so (ttsim):
# runs CMD... with the card's ttnn 0.63.0 wheel ($TTSIM_VENV/bin/python as "python") on the simulator.
#   in_image.sh python grade_one.py FOLDER
set -euo pipefail
VENV=${TTSIM_VENV:?a venv with ttnn==0.63.0 and torch (ttsim.sh venv)}
site=$(env -u PYTHONPATH "$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
# tt-metal 0.63 reads the SoC descriptor beside the library. Without ETH cores: 0.63 addresses them in translated
# coordinates ttsim does not map, and one-chip kernels never use them.
sed '/^eth:/,/^ *\]/c\eth:\n  []' "$site/ttnn/tt_metal/soc_descriptors/blackhole_140_arch.yaml" >/sim/soc_descriptor.yaml
export TT_METAL_SIMULATOR=/sim/libttsim.so TTSIM_REAL=/sim/real.so TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_DISABLE_SFPLOADMACRO=1  # ttsim does not model SFPLOADMACRO; tt-metal takes its plain SFPU path
export PATH="$VENV/bin:$PATH"
cd /tmp
exec env -u TT_METAL_HOME -u PYTHONPATH -u LD_LIBRARY_PATH "$@"
