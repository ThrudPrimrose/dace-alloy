#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Copies the Tenstorrent study (this folder) into an alloy-tenstorrent checkout, whose .daisy/ workflows run it on the
# Blackhole card on a push (Daisytuner's service watches that repository). alloy is the source; the export notes the
# alloy commit in agents/FROM_ALLOY. The runner and the help tools stay in alloy (agents/run_agent.py, agents/tools):
# they run on ault, not on the card.
#   agents/tensix/export.sh ~/Work/alloy-tenstorrent    # then commit and push there (agents or rows branch)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=${1:?an alloy-tenstorrent checkout}
for part in agents rows; do
  rsync -a --delete --exclude verdicts.json --exclude venv/ --exclude __pycache__/ --exclude .ttnn_runtime_artifacts/ \
    --exclude sfpi.txz "$HERE/$part/" "$TREE/$part/"
done
mkdir -p "$TREE/agents/e3"
cp -f "$HERE/../softhier/e3/graupel_state.f32" "$HERE/../softhier/e3/graupel_ref.f32" "$TREE/agents/e3/"
echo "alloy $(git -C "$HERE" rev-parse HEAD)" > "$TREE/agents/FROM_ALLOY"
